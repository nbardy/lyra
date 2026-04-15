# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from typing import Any, Optional

import torch

from cosmos_predict1.diffusion.inference.inference_utils import (
    compute_num_latent_frames,
    get_video_batch,
    load_model_by_config,
    prepare_data_batch,
)
from cosmos_predict1.diffusion.model.model_gen3c import DiffusionGen3CModel
from cosmos_predict1.diffusion.inference.world_generation_pipeline import DiffusionVideo2WorldGenerationPipeline
from cosmos_predict1.utils import log


def _mem_debug_enabled() -> bool:
    return os.environ.get("GFLOW_LYRA_MEM_DEBUG", "").lower() in {"1", "true", "yes", "on"}


def _bytes_human(value: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f}{unit}"
        size /= 1024.0
    return f"{value}B"


def _tensor_bytes(value: Any) -> int:
    if not isinstance(value, torch.Tensor):
        return 0
    return int(value.numel() * value.element_size())


def _log_cuda_memory(stage: str, **fields: Any) -> None:
    if not _mem_debug_enabled() or not torch.cuda.is_available():
        return
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    payload = {
        "allocated": _bytes_human(int(torch.cuda.memory_allocated())),
        "reserved": _bytes_human(int(torch.cuda.memory_reserved())),
        "max_allocated": _bytes_human(int(torch.cuda.max_memory_allocated())),
        "free": _bytes_human(int(free_bytes)),
        "total": _bytes_human(int(total_bytes)),
    }
    payload.update(fields)
    rendered = " ".join(f"{key}={value}" for key, value in payload.items())
    log.info(f"[gflow_mem] {stage} {rendered}")


def _log_tensor(stage: str, name: str, value: Any) -> None:
    if not _mem_debug_enabled() or not isinstance(value, torch.Tensor):
        return
    log.info(
        f"[gflow_mem] {stage} {name} "
        f"shape={tuple(value.shape)} dtype={value.dtype} device={value.device} "
        f"bytes={_bytes_human(_tensor_bytes(value))}"
    )


def _log_exec_state(stage: str, model: Any) -> None:
    if not _mem_debug_enabled():
        return
    param_count = 0
    grad_param_count = 0
    for param in model.parameters():
        param_count += 1
        if param.requires_grad:
            grad_param_count += 1
    net = getattr(model, "net", None)
    log.info(
        "[gflow_exec] "
        f"{stage} "
        f"grad_enabled={torch.is_grad_enabled()} "
        f"inference_mode={torch.is_inference_mode_enabled()} "
        f"model_training={getattr(model, 'training', 'n/a')} "
        f"net_training={getattr(net, 'training', 'n/a')} "
        f"grad_params={grad_param_count}/{param_count}"
    )

class Gen3cPipeline(DiffusionVideo2WorldGenerationPipeline):
    def __init__(
        self,
        inference_type: str,
        checkpoint_dir: str,
        checkpoint_name: str,
        model_config_name: Optional[str] = None,
        attention_backend: str = "transformer_engine",
        prompt_upsampler_dir: Optional[str] = None,
        enable_prompt_upsampler: bool = True,
        has_text_input: bool = True,
        offload_network: bool = False,
        offload_tokenizer: bool = False,
        offload_text_encoder_model: bool = False,
        offload_prompt_upsampler: bool = False,
        offload_guardrail_models: bool = False,
        disable_guardrail: bool = False,
        disable_prompt_encoder: bool = False,
        guidance: float = 7.0,
        num_steps: int = 35,
        height: int = 704,
        width: int = 1280,
        fps: int = 24,
        num_video_frames: int = 121,
        seed: int = 0,
        latent_forward_chunk_size: int = 0,
        add_input_frames_guidance: bool = False,
    ):
        """Initialize diffusion world generation pipeline.

        Args:
            inference_type: Type of world generation ('text2world' or 'video2world')
            checkpoint_dir: Base directory containing model checkpoints
            checkpoint_name: Name of the diffusion transformer checkpoint to use
            prompt_upsampler_dir: Directory containing prompt upsampler model weights
            enable_prompt_upsampler: Whether to use prompt upsampling
            has_text_input: Whether the pipeline takes text input for world generation
            offload_network: Whether to offload diffusion transformer after inference
            offload_tokenizer: Whether to offload tokenizer after inference
            offload_text_encoder_model: Whether to offload T5 model after inference
            offload_prompt_upsampler: Whether to offload prompt upsampler
            offload_guardrail_models: Whether to offload guardrail models
            disable_guardrail: Whether to disable guardrail
            disable_prompt_encoder: Whether to disable prompt encoder
            guidance: Classifier-free guidance scale
            num_steps: Number of diffusion sampling steps
            height: Height of output video
            width: Width of output video
            fps: Frames per second of output video
            num_video_frames: Number of frames to generate
            seed: Random seed for sampling
        """
        self.model_config_name = model_config_name
        self.attention_backend = attention_backend
        self.latent_forward_chunk_size = latent_forward_chunk_size
        self.add_input_frames_guidance = add_input_frames_guidance
        super().__init__(
            inference_type=inference_type,
            checkpoint_dir=checkpoint_dir,
            checkpoint_name=checkpoint_name,
            prompt_upsampler_dir=prompt_upsampler_dir,
            enable_prompt_upsampler=enable_prompt_upsampler,
            has_text_input=has_text_input,
            offload_network=offload_network,
            offload_tokenizer=offload_tokenizer,
            offload_text_encoder_model=offload_text_encoder_model,
            offload_prompt_upsampler=offload_prompt_upsampler,
            offload_guardrail_models=offload_guardrail_models,
            disable_guardrail=disable_guardrail,
            disable_prompt_encoder=disable_prompt_encoder,
            guidance=guidance,
            num_steps=num_steps,
            height=height,
            width=width,
            fps=fps,
            num_video_frames=num_video_frames,
            seed=seed,
            num_input_frames=1,
        )

    def _load_model(self):
        config_name_overrides = {
            "Gen3C-Cosmos-7B": "GEN3C_Cosmos_7B",
            "Gen3C-Cosmos-7B-4gpu_80gb": "GEN3C_Cosmos_7B_4gpu_80gb",
            "Gen3C-Cosmos-7B-384-t121": "GEN3C_Cosmos_7B_384_t121",
            "Gen3C-Cosmos-7B-8gpu_40gb": "GEN3C_Cosmos_7B_8gpu_40gb",
            "Gen3C-Cosmos-7B-384-t25": "GEN3C_Cosmos_7B_384_t25",
            "Gen3C-Cosmos-7B-4gpu_40gb": "GEN3C_Cosmos_7B_4gpu_40gb",
            "Gen3C-Cosmos-7B-24x24-t25": "GEN3C_Cosmos_7B_24x24_t25",
            "Cosmos-Predict1-7B-Video2World": "Cosmos_Predict1_Video2World_7B",
            "Cosmos-Predict1-14B-Video2World": "Cosmos_Predict1_Video2World_14B",
            "Cosmos-Predict1-7B-Video2World_post-trained": "Cosmos_Predict1_Video2World_7B_Post_trained",
            "Cosmos-Predict1-7B-Video2World_post-trained-4gpu_80gb": "Cosmos_Predict1_Video2World_7B_Post_trained_4gpu_80gb",
            "Cosmos-Predict1-7B-Video2World_post-trained-8gpu_40gb": "Cosmos_Predict1_Video2World_7B_Post_trained_8gpu_40gb",
            "Cosmos-Predict1-7B-Video2World_post-trained-4gpu_40gb": "Cosmos_Predict1_Video2World_7B_Post_trained_4gpu_40gb",
            "Cosmos-Predict1-7B-Video2World_post-trained-lora": "Cosmos_Predict1_Video2World_7B_Post_trained_lora",
            "Cosmos-Predict1-14B-Video2World_post-trained": "Cosmos_Predict1_Video2World_14B_Post_trained",
        }
        config_job_name = config_name_overrides.get(self.model_config_name, self.model_name)
        previous_backend = os.environ.get("GFLOW_GEN3C_ATTN_BACKEND")
        os.environ["GFLOW_GEN3C_ATTN_BACKEND"] = self.attention_backend
        try:
            self.model = load_model_by_config(
                config_job_name=config_job_name,
                config_file="cosmos_predict1/diffusion/config/config.py",
                model_class=DiffusionGen3CModel,
            )
            self.model.eval().requires_grad_(False)
        finally:
            if previous_backend is None:
                os.environ.pop("GFLOW_GEN3C_ATTN_BACKEND", None)
            else:
                os.environ["GFLOW_GEN3C_ATTN_BACKEND"] = previous_backend

    def generate(
        self,
        prompt: str,
        image_path: str,
        rendered_warp_images: torch.Tensor,
        rendered_warp_masks: torch.Tensor,
        negative_prompt: Optional[str] = None,
        return_latents: bool = False,
    ) -> Any:
        """Generate video from text prompt and optional image.

        Pipeline steps:
        1. Run safety checks on input prompt
        2. Enhance prompt using upsampler if enabled
        3. Run safety checks on upsampled prompt if applicable
        4. Convert prompt to embeddings
        5. Generate video frames using diffusion
        6. Run safety checks and apply face blur on generated video frames

        Args:
            prompt: Text description of desired video
            image_  path: Path to conditioning image
            rendered_warp_images: Rendered warp images
            rendered_warp_masks: Rendered warp masks
            negative_prompt: Optional text to guide what not to generate

        Returns:
            tuple: (
                Generated video frames as uint8 np.ndarray [T, H, W, C],
                Final prompt used for generation (may be enhanced)
            ), or None if content fails guardrail safety checks
        """
        if type(image_path) == str:
            log.info(f"Run with image path: {image_path}")
        log.info(f"Run with negative prompt: {negative_prompt}")
        log.info(f"Run with prompt upsampler: {self.enable_prompt_upsampler}")

        log.info(f"Run with prompt: {prompt}")
        if not self.disable_guardrail:
            log.info(f"Run guardrail on {'upsampled' if self.enable_prompt_upsampler else 'text'} prompt")
            is_safe = self._run_guardrail_on_prompt_with_offload(prompt)
            if not is_safe:
                log.critical(f"Input {'upsampled' if self.enable_prompt_upsampler else 'text'} prompt is not safe")
                return None
            log.info(f"Pass guardrail on {'upsampled' if self.enable_prompt_upsampler else 'text'} prompt")
        else:
            log.info("Not running guardrail")

        log.info("Run text embedding on prompt")
        if negative_prompt:
            prompts = [prompt, negative_prompt]
        else:
            prompts = [prompt]
        prompt_embeddings, _ = self._run_text_embedding_on_prompt_with_offload(prompts)
        prompt_embedding = prompt_embeddings[0]
        negative_prompt_embedding = prompt_embeddings[1] if negative_prompt else None
        log.info("Finish text embedding on prompt")

        # Generate video
        log.info("Run generation")
        _log_cuda_memory("before_generate")
        gen_dict = self._run_model_with_offload(
            prompt_embedding,
            negative_prompt_embedding=negative_prompt_embedding,
            image_or_video_path=image_path,
            rendered_warp_images=rendered_warp_images,
            rendered_warp_masks=rendered_warp_masks,
            return_latents=return_latents,
        )
        video = gen_dict["video"]
        _log_cuda_memory("after_generate")
        log.info("Finish generation")

        if not self.disable_guardrail:
            log.info("Run guardrail on generated video")
            video = self._run_guardrail_on_video_with_offload(video)
            if video is None:
                log.critical("Generated video is not safe")
                return None
            log.info("Pass guardrail on generated video")
        if return_latents:
            return video, prompt, gen_dict["latents"]
        else:
            return video, prompt

    def _run_model_with_offload(
        self,
        prompt_embedding: torch.Tensor,
        image_or_video_path: str,
        rendered_warp_images: torch.Tensor,
        rendered_warp_masks: torch.Tensor,
        negative_prompt_embedding: Optional[torch.Tensor] = None,
        return_latents: bool = False,
    ) -> Any:
        """Generate world representation with automatic model offloading.

        Wraps the core generation process with model loading/offloading logic
        to minimize GPU memory usage during inference.

        Args:
            prompt_embedding: Text embedding tensor from T5 encoder
            image_or_video_path: Path to conditioning image or video
            negative_prompt_embedding: Optional embedding for negative prompt guidance

        Returns:
            np.ndarray: Generated world representation as numpy array
        """
        if self.offload_tokenizer:
            self._load_tokenizer()

        condition_latent = self._run_tokenizer_encoding(image_or_video_path)
        _log_tensor("tokenizer", "condition_latent", condition_latent)
        _log_cuda_memory("after_tokenizer_encode")

        data_batch, state_shape = get_video_batch(
            model=self.model,
            prompt_embedding=prompt_embedding,
            negative_prompt_embedding=negative_prompt_embedding,
            height=self.height,
            width=self.width,
            fps=self.fps,
            num_video_frames=self.num_video_frames,
        )
        tokenizer_timing = self._tokenizer_timing_metadata()
        num_of_latent_condition = compute_num_latent_frames(self.model, self.num_input_frames)
        data_batch["condition_video_pose_latent"] = self.model.encode_warped_frames(
            rendered_warp_images,
            rendered_warp_masks,
            self.model.tensor_kwargs["dtype"],
        )
        _log_tensor("warps", "condition_video_pose_latent", data_batch["condition_video_pose_latent"])
        _log_tensor("warps", "rendered_warp_images", rendered_warp_images)
        _log_tensor("warps", "rendered_warp_masks", rendered_warp_masks)
        _log_cuda_memory("after_encode_warped_frames")
        del rendered_warp_images
        del rendered_warp_masks
        _log_cuda_memory("after_delete_warps")

        if self.offload_tokenizer:
            # Batch/state-shape prep still needs tokenizer metadata. Once that is
            # done, move the tokenizer/VAE off GPU for the expensive diffusion
            # forward and reload it only for decode.
            self._offload_tokenizer()
            torch.cuda.empty_cache()
            _log_cuda_memory("after_tokenizer_offload")

        if self.offload_network:
            self._load_network()
            _log_cuda_memory("after_network_load")

        _log_tensor("batch", "t5_text_embeddings", data_batch.get("t5_text_embeddings"))
        _log_tensor("batch", "video", data_batch.get("video"))
        _log_tensor("batch", "condition_video_pose_latent", data_batch.get("condition_video_pose_latent"))
        _log_cuda_memory("before_run_model")

        try:
            if self.latent_forward_chunk_size > 0 and state_shape[1] > self.latent_forward_chunk_size:
                sample = self._run_model_chunked(
                    condition_latent=condition_latent,
                    prompt_embedding=prompt_embedding,
                    negative_prompt_embedding=negative_prompt_embedding,
                    condition_video_pose_latent=data_batch["condition_video_pose_latent"],
                    num_of_latent_condition=num_of_latent_condition,
                    tokenizer_timing=tokenizer_timing,
                )
            else:
                sample = self._run_model(
                    condition_latent,
                    data_batch,
                    state_shape,
                    num_of_latent_condition,
                )
        except torch.OutOfMemoryError:
            _log_cuda_memory("oom_inside_run_model")
            raise

        if return_latents:
            latents = sample
        _log_cuda_memory("after_run_model")

        if self.offload_network:
            self._offload_network()
            _log_cuda_memory("after_network_offload")

        if self.offload_tokenizer:
            self._load_tokenizer()
            _log_cuda_memory("after_tokenizer_reload")

        sample = self._run_tokenizer_decoding(sample)
        _log_cuda_memory("after_tokenizer_decode")

        if self.offload_tokenizer:
            self._offload_tokenizer()

        out_dict = {"video": sample}
        if return_latents:
            out_dict["latents"] = latents
        return out_dict

    def _tokenizer_timing_metadata(self) -> dict[str, Any]:
        video_vae = self.model.tokenizer.video_vae
        return {
            "pixel_chunk_duration": int(video_vae.pixel_chunk_duration),
            "latent_chunk_duration": int(video_vae.latent_chunk_duration),
            "temporal_compression_factor": int(video_vae.temporal_compression_factor),
            "is_casual": bool(getattr(video_vae, "is_casual", True)),
        }

    def _pixel_frames_from_latent_frames(self, num_latent_frames: int, tokenizer_timing: dict[str, Any]) -> int:
        if num_latent_frames == 1:
            return 1
        temporal_compression_factor = int(tokenizer_timing["temporal_compression_factor"])
        if not bool(tokenizer_timing["is_casual"]):
            return num_latent_frames * temporal_compression_factor

        latent_chunk_duration = int(tokenizer_timing["latent_chunk_duration"])
        pixel_chunk_duration = int(tokenizer_timing["pixel_chunk_duration"])
        full_chunks = num_latent_frames // latent_chunk_duration
        remainder = num_latent_frames % latent_chunk_duration
        num_pixel_frames = full_chunks * pixel_chunk_duration
        if remainder == 1:
            num_pixel_frames += 1
        elif remainder > 1:
            num_pixel_frames += 1 + (remainder - 1) * temporal_compression_factor
        return num_pixel_frames

    def _run_model_chunked(
        self,
        *,
        condition_latent: torch.Tensor,
        prompt_embedding: torch.Tensor,
        negative_prompt_embedding: Optional[torch.Tensor],
        condition_video_pose_latent: torch.Tensor,
        num_of_latent_condition: int,
        tokenizer_timing: dict[str, Any],
    ) -> torch.Tensor:
        total_latent_t = int(condition_video_pose_latent.shape[2])
        chunk_latent_t = int(self.latent_forward_chunk_size)
        if total_latent_t % chunk_latent_t != 0:
            raise ValueError(
                f"latent_forward_chunk_size={chunk_latent_t} must divide total latent length {total_latent_t}"
            )

        sample_chunks: list[torch.Tensor] = []
        _log_cuda_memory(
            "before_run_model_chunked",
            total_latent_t=total_latent_t,
            chunk_latent_t=chunk_latent_t,
        )
        for chunk_index, start in enumerate(range(0, total_latent_t, chunk_latent_t)):
            end = start + chunk_latent_t
            chunk_num_video_frames = self._pixel_frames_from_latent_frames(chunk_latent_t, tokenizer_timing)
            chunk_batch = prepare_data_batch(
                height=self.height,
                width=self.width,
                num_frames=chunk_num_video_frames,
                fps=self.fps,
                prompt_embedding=prompt_embedding,
                negative_prompt_embedding=negative_prompt_embedding,
            )
            chunk_state_shape = [
                int(condition_latent.shape[1]),
                chunk_latent_t,
                int(condition_latent.shape[3]),
                int(condition_latent.shape[4]),
            ]
            if condition_latent.shape[2] >= total_latent_t:
                chunk_condition_latent = condition_latent[:, :, start:end].contiguous()
            else:
                chunk_condition_latent = condition_latent
            remaining_condition_t = max(0, int(num_of_latent_condition) - start)
            chunk_num_condition_t = min(
                remaining_condition_t,
                chunk_latent_t,
                int(chunk_condition_latent.shape[2]),
            )
            chunk_batch["condition_video_pose_latent"] = condition_video_pose_latent[:, :, start:end].contiguous()
            _log_tensor("chunked", f"condition_latent_{chunk_index}", chunk_condition_latent)
            _log_tensor("chunked", f"condition_video_pose_latent_{chunk_index}", chunk_batch["condition_video_pose_latent"])
            _log_cuda_memory(
                "before_run_model_chunk",
                chunk_index=chunk_index,
                chunk_start=start,
                chunk_end=end,
                chunk_num_video_frames=chunk_num_video_frames,
                chunk_num_condition_t=chunk_num_condition_t,
            )
            chunk_sample = self._run_model(
                chunk_condition_latent,
                chunk_batch,
                chunk_state_shape,
                chunk_num_condition_t,
            )
            sample_chunks.append(chunk_sample.cpu())
            del chunk_sample
            del chunk_batch
            torch.cuda.empty_cache()
            _log_cuda_memory(
                "after_run_model_chunk",
                chunk_index=chunk_index,
                chunk_start=start,
                chunk_end=end,
            )

        sample = torch.cat(sample_chunks, dim=2).to(device=condition_latent.device)
        _log_tensor("chunked", "sample_concat", sample)
        _log_cuda_memory("after_run_model_chunked")
        return sample

    def _run_model(
        self,
        condition_latent: torch.Tensor,
        data_batch: dict[str, Any],
        state_shape: list[int],
        num_of_latent_condition: int,
    ) -> Any:
        if condition_latent.shape[2] < state_shape[1]:
            b, c, t, h, w = condition_latent.shape
            condition_latent = torch.cat(
                [
                    condition_latent,
                    condition_latent.new_zeros(b, c, state_shape[1] - t, h, w),
                ],
                dim=2,
            ).contiguous()

        _log_exec_state("before_generate_samples", self.model)
        with torch.inference_mode():
            video = self.model.generate_samples_from_batch(
                data_batch,
                guidance=self.guidance,
                state_shape=state_shape,
                num_steps=self.num_steps,
                is_negative_prompt=True,
                seed=self.seed,
                condition_latent=condition_latent,
                num_condition_t=num_of_latent_condition,
                condition_augment_sigma=0.001,
                add_input_frames_guidance=self.add_input_frames_guidance,
            )
        _log_exec_state("after_generate_samples", self.model)

        return video
