#!/usr/bin/env python3
"""Export FunASR components (VAD/ASR/PUNC) to ONNX.

ASR (Paraformer) follows /home/cars-paraformer/export_onnx_direct.py: the fused
graph must be patched to be loadable by GE / ORT-CANN:

  Patch 1  sequence_mask: arange -> cumsum; pass max_seq_len from tensor shape
  Patch 2  cif_v1_export: remove the data-dependent `if fire_idxs.sum()==0`
  Patch 3  dynamic_axes: logits_length -> feats_length, token_num -> batch_size
  Patch 4  insert Max(ReduceMax, 1) for max_label_len to avoid empty tensors
  opset    ASR uses 12 (GE parser does not support opset 14 ReduceSum)

The N-gram LM (`TLG.fst`) is not a PyTorch model and cannot be exported to ONNX.
"""

import argparse
import os
import sys
from pathlib import Path


def resolve_model(model, model_dir):
    path = Path(model).expanduser()
    if path.exists():
        return str(path)
    local = Path(model_dir).expanduser() / model
    if local.exists():
        return str(local)
    return model


def build_component(model_id, device="cpu", load_weights=True):
    import funasr  # noqa: F401  (registers model/tokenizer/frontend classes)
    from funasr.download.download_model_from_hub import download_model
    from funasr.register import tables
    from funasr.train_utils.load_pretrained_model import load_pretrained_model
    from funasr.utils.misc import deep_update

    kwargs = download_model(model=model_id, device=device)

    if kwargs.get("tokenizer") is not None:
        tokenizer_class = tables.tokenizer_classes.get(kwargs["tokenizer"])
        if tokenizer_class is None:
            raise RuntimeError(f"unknown tokenizer: {kwargs['tokenizer']}")
        tokenizer = tokenizer_class(**(kwargs.get("tokenizer_conf") or {}))
        kwargs["tokenizer"] = tokenizer
        token_list = getattr(tokenizer, "token_list", None)
        if token_list is None and hasattr(tokenizer, "get_vocab"):
            token_list = tokenizer.get_vocab()
        kwargs["token_list"] = token_list
        if token_list is not None:
            kwargs["vocab_size"] = len(token_list)
        elif hasattr(tokenizer, "get_vocab_size"):
            kwargs["vocab_size"] = tokenizer.get_vocab_size()
        else:
            kwargs["vocab_size"] = -1
    else:
        kwargs.setdefault("vocab_size", -1)

    if kwargs.get("frontend") is not None:
        frontend_class = tables.frontend_classes.get(kwargs["frontend"])
        if frontend_class is None:
            raise RuntimeError(f"unknown frontend: {kwargs['frontend']}")
        frontend = frontend_class(**(kwargs.get("frontend_conf") or {}))
        kwargs["frontend"] = frontend
        kwargs["input_size"] = (
            frontend.output_size() if hasattr(frontend, "output_size") else None
        )
    else:
        kwargs.setdefault("input_size", None)

    model_class = tables.model_classes.get(kwargs["model"])
    if model_class is None:
        raise RuntimeError(f"unknown model class: {kwargs['model']}")
    model_conf = {}
    deep_update(model_conf, kwargs.get("model_conf", {}))
    deep_update(model_conf, kwargs)
    model = model_class(**model_conf)

    if load_weights:
        init_param = kwargs.get("init_param")
        if init_param and os.path.exists(init_param):
            load_pretrained_model(
                model=model,
                path=init_param,
                ignore_init_mismatch=kwargs.get("ignore_init_mismatch", True),
                oss_bucket=None,
                scope_map=kwargs.get("scope_map", []),
                excludes=kwargs.get("excludes", None),
            )

    model.eval()
    model.to(device)
    kwargs["device"] = device
    return model, kwargs

MODEL_IDS = {
    "asr": os.environ.get("ASR_MODEL_ID")
    or "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "vad": os.environ.get("VAD_MODEL_ID")
    or "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    "punc": os.environ.get("PUNC_MODEL_ID")
    or "iic/punc_ct-transformer_cn-en-common-vocab471067-large",
}


# ---------------------------------------------------------------------------
# Paraformer / GE-CANN patches
# ---------------------------------------------------------------------------

def patch_sequence_mask_no_arange():
    import torch
    from funasr.utils.torch_function import sequence_mask

    def patched_forward(self, lengths, max_seq_len=None, dtype=torch.float32, device=None):
        if max_seq_len is None:
            max_seq_len = lengths.max()
        if torch.is_tensor(max_seq_len):
            max_seq_len = max_seq_len.to(torch.int64)
        ones = torch.ones(max_seq_len, dtype=torch.int64, device=lengths.device)
        row_vector = ones.cumsum(0) - 1
        row_vector = row_vector.unsqueeze(0)
        matrix = torch.unsqueeze(lengths, dim=-1).reshape(-1, 1)
        mask = row_vector < matrix
        return mask.type(dtype).to(device) if device is not None else mask.type(dtype)

    sequence_mask.forward = patched_forward

    from funasr.models.sanm.encoder import SANMEncoderExport

    def patched_encoder_forward(self, speech, speech_lengths, online=False):
        if not online:
            speech = speech * self._output_size**0.5
        mask = self.make_pad_mask(speech_lengths, max_seq_len=speech.size(1))
        mask = self.prepare_mask(mask)
        xs_pad = speech if self.embed is None else self.embed(speech)
        encoder_outs = self.model.encoders0(xs_pad, mask)
        xs_pad, masks = encoder_outs[0], encoder_outs[1]
        encoder_outs = self.model.encoders(xs_pad, mask)
        xs_pad, masks = encoder_outs[0], encoder_outs[1]
        xs_pad = self.model.after_norm(xs_pad)
        if self.ctc_linear is not None:
            import torch.nn.functional as F

            xs_pad = self.ctc_linear(xs_pad)
            xs_pad = F.softmax(xs_pad, dim=2)
        return xs_pad, speech_lengths

    SANMEncoderExport.forward = patched_encoder_forward

    def patched_decoder_forward(
        self, hs_pad, hlens, ys_in_pad, ys_in_lens, return_hidden=False, return_both=False
    ):
        tgt = ys_in_pad
        tgt_mask = self.make_pad_mask(ys_in_lens, max_seq_len=ys_in_pad.size(1))
        tgt_mask, _ = self.prepare_mask(tgt_mask)
        memory = hs_pad
        memory_mask = self.make_pad_mask(hlens, max_seq_len=hs_pad.size(1))
        _, memory_mask = self.prepare_mask(memory_mask)
        x = tgt
        x, tgt_mask, memory, memory_mask, _ = self.model.decoders(
            x, tgt_mask, memory, memory_mask
        )
        if self.model.decoders2 is not None:
            x, tgt_mask, memory, memory_mask, _ = self.model.decoders2(
                x, tgt_mask, memory, memory_mask
            )
        x, tgt_mask, memory, memory_mask, _ = self.model.decoders3(
            x, tgt_mask, memory, memory_mask
        )
        hidden = self.after_norm(x)
        if self.output_layer is not None and return_hidden is False:
            return self.output_layer(hidden), ys_in_lens
        if return_both:
            return self.output_layer(hidden), hidden, ys_in_lens
        return hidden, ys_in_lens

    # FunASR 里 ParaformerSANMDecoderExport 有重复实现（paraformer / e_paraformer），
    # 后 import 的会覆盖全局 registry。export_meta 是从 registry 取类，因此不能按
    # 模块路径 import 后打 patch，否则会打到未被导出的那个类对象上。
    from funasr.register import tables

    decoder_classes = {
        cls
        for key, cls in tables.decoder_classes.items()
        if key == "ParaformerSANMDecoderExport"
        or cls.__name__ == "ParaformerSANMDecoderExport"
    }
    if not decoder_classes:
        raise RuntimeError("ParaformerSANMDecoderExport is not registered")
    for cls in decoder_classes:
        cls.forward = patched_decoder_forward
        print(f"    patched decoder class: {cls.__module__}.{cls.__name__}")

    registry_cls = tables.decoder_classes.get("ParaformerSANMDecoderExport")
    if registry_cls is not None and registry_cls.forward is not patched_decoder_forward:
        raise RuntimeError(
            "ParaformerSANMDecoderExport registry class was not patched: "
            f"{registry_cls.__module__}.{registry_cls.__name__}"
        )

    from funasr.models.paraformer import export_meta as paraformer_export_meta

    def patched_export_forward(self, speech, speech_lengths):
        batch = {"speech": speech, "speech_lengths": speech_lengths}
        enc, enc_len = self.encoder(**batch)
        mask = self.make_pad_mask(enc_len, max_seq_len=enc.size(1))[:, None, :]
        pre_acoustic_embeds, pre_token_length, _, _ = self.predictor(enc, mask)
        pre_token_length = pre_token_length.floor().type(torch.int32)
        decoder_out, _ = self.decoder(
            enc, enc_len, pre_acoustic_embeds, pre_token_length
        )
        decoder_out = torch.log_softmax(decoder_out, dim=-1)
        return decoder_out, pre_token_length

    paraformer_export_meta.export_forward = patched_export_forward
    print("    patched sequence_mask / encoder / decoder / export_forward")


def patch_cif_v1_remove_if():
    import torch
    import funasr.models.paraformer.cif_predictor as cif_module

    def cif_v1_export_no_if(hidden, alphas, threshold: float):
        device = hidden.device
        dtype = hidden.dtype
        batch_size, len_time, hidden_size = hidden.size()
        threshold = torch.tensor([threshold], dtype=alphas.dtype).to(alphas.device)

        frames = torch.zeros(batch_size, len_time, hidden_size, dtype=dtype, device=device)
        fires = torch.zeros(batch_size, len_time, dtype=dtype, device=device)

        prefix_sum = torch.cumsum(alphas, dim=1, dtype=torch.float64).to(torch.float32)
        prefix_sum_floor = torch.floor(prefix_sum)
        dislocation_prefix_sum = torch.roll(prefix_sum, 1, dims=1)
        dislocation_prefix_sum_floor = torch.floor(dislocation_prefix_sum)
        dislocation_prefix_sum_floor[:, 0] = 0
        dislocation_diff = prefix_sum_floor - dislocation_prefix_sum_floor
        fire_idxs = dislocation_diff > 0
        fires[fire_idxs] = 1
        fires = fires + prefix_sum - prefix_sum_floor

        prefix_sum_hidden = torch.cumsum(
            alphas.unsqueeze(-1).repeat((1, 1, hidden_size)) * hidden, dim=1
        )
        frames = prefix_sum_hidden[fire_idxs]
        shift_frames = torch.roll(frames, 1, dims=0)

        batch_len = fire_idxs.sum(1)
        batch_idxs = torch.cumsum(batch_len, dim=0)
        shift_batch_idxs = torch.roll(batch_idxs, 1, dims=0)
        shift_batch_idxs[0] = 0
        shift_frames[shift_batch_idxs] = 0

        remains = fires - torch.floor(fires)
        remain_frames = (
            remains[fire_idxs].unsqueeze(-1).repeat((1, hidden_size)) * hidden[fire_idxs]
        )
        shift_remain_frames = torch.roll(remain_frames, 1, dims=0)
        shift_remain_frames[shift_batch_idxs] = 0
        frames = frames - shift_frames + shift_remain_frames - remain_frames

        max_label_len = alphas.sum(dim=-1)
        max_label_len = torch.floor(max_label_len).max().to(dtype=torch.int64)
        frame_fires = torch.zeros(
            batch_size, max_label_len, hidden_size, dtype=dtype, device=device
        )
        indices = torch.arange(max_label_len, device=device).expand(batch_size, -1)
        frame_fires_idxs = indices < batch_len.unsqueeze(1)
        frame_fires[frame_fires_idxs] = frames
        return frame_fires, fires

    cif_module.cif_v1_export = cif_v1_export_no_if
    print("    patched cif_v1_export (removed data-dependent if/else)")


def patch_predictor_reduce_max(onnx_path):
    import onnx
    from onnx import TensorProto, helper

    m = onnx.load(onnx_path)
    reduce_max_node = None
    for n in m.graph.node:
        if n.name == "/predictor/ReduceMax" and n.op_type == "ReduceMax":
            reduce_max_node = n
            break
    if reduce_max_node is None:
        print("    no /predictor/ReduceMax found, skip")
        return

    reduce_max_output = reduce_max_node.output[0]
    import onnx.shape_inference

    m_inferred = onnx.shape_inference.infer_shapes(m)
    rm_type = TensorProto.FLOAT
    for vi in m_inferred.graph.value_info:
        if vi.name == reduce_max_output:
            rm_type = vi.type.tensor_type.elem_type
            break

    one_name = "/predictor/max_label_len_one_const"
    max_output = reduce_max_output + "_maxed"
    m.graph.initializer.append(helper.make_tensor(one_name, rm_type, [], [1]))
    max_node = helper.make_node(
        "Max",
        inputs=[reduce_max_output, one_name],
        outputs=[max_output],
        name="/predictor/max_label_len_max",
    )
    idx = list(m.graph.node).index(reduce_max_node)
    m.graph.node.insert(idx + 1, max_node)
    for n in m.graph.node:
        if n.name == "/predictor/max_label_len_max":
            continue
        for i, inp in enumerate(n.input):
            if inp == reduce_max_output:
                n.input[i] = max_output
    onnx.save(m, onnx_path)
    print(f"    inserted Max({reduce_max_output}, 1) -> {max_output}")


def export_single_onnx(exported, export_dir, opset, patch_dynamic_axes):
    import torch

    dummy = exported.export_dummy_inputs()
    if isinstance(dummy, torch.Tensor):
        dummy = (dummy,)
    else:
        dummy = tuple(dummy)

    name = exported.export_name
    name = name if isinstance(name, str) else name()
    if not name.endswith(".onnx"):
        name += ".onnx"
    path = os.path.join(export_dir, name)

    dynamic_axes = exported.export_dynamic_axes()
    if patch_dynamic_axes and dynamic_axes:
        dynamic_axes = dict(dynamic_axes)
        if "logits" in dynamic_axes and isinstance(dynamic_axes["logits"], dict):
            dynamic_axes["logits"] = dict(dynamic_axes["logits"])
            dynamic_axes["logits"][1] = "feats_length"
        if "token_num" in dynamic_axes and isinstance(dynamic_axes["token_num"], dict):
            dynamic_axes["token_num"] = dict(dynamic_axes["token_num"])
            dynamic_axes["token_num"][0] = "batch_size"

    with torch.no_grad():
        torch.onnx.export(
            exported,
            dummy,
            path,
            verbose=False,
            do_constant_folding=True,
            opset_version=opset,
            input_names=exported.export_input_names(),
            output_names=exported.export_output_names(),
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    print(f"    exported {name} ({os.path.getsize(path) / 1024 / 1024:.1f} MB)")

    if patch_dynamic_axes:
        patch_predictor_reduce_max(path)
    return path


def verify(path, model_id, output_dir):
    import onnx
    from collections import Counter

    m = onnx.load(path)
    ops = Counter(n.op_type for n in m.graph.node)
    print(f"    nodes={len(m.graph.node)} Range={ops.get('Range', 0)} If={ops.get('If', 0)} Max={ops.get('Max', 0)}")
    print(
        "    inputs : "
        + ", ".join(
            f"{i.name}{[d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]}"
            for i in m.graph.input
        )
    )
    print(
        "    outputs: "
        + ", ".join(
            f"{o.name}{[d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]}"
            for o in m.graph.output
        )
    )
    if ops.get("Range", 0) > 0 or ops.get("If", 0) > 0:
        print("    WARNING: Range/If nodes still present; CANN may reject this graph")


def export_component(name, model_id, args):
    import torch

    src = resolve_model(model_id, args.pytorch_model_dir)
    print(f"[{name}] loading PyTorch model: {src}")
    model, kwargs = build_component(src, device=args.device, load_weights=True)
    model = model.to(device=args.device)
    kwargs["device"] = args.device
    kwargs["type"] = "onnx"
    kwargs["quantize"] = False
    kwargs.pop("model", None)

    out_dir = os.path.join(args.output_dir, model_id)
    os.makedirs(out_dir, exist_ok=True)

    if name == "asr":
        print("[asr] applying GE/CANN patches")
        patch_sequence_mask_no_arange()
        patch_cif_v1_remove_if()
        opset = args.asr_opset
    else:
        opset = args.opset

    exported = model.export(**kwargs)
    path = export_single_onnx(exported, out_dir, opset, patch_dynamic_axes=(name == "asr"))
    verify(path, model_id, out_dir)
    return path


def main():
    parser = argparse.ArgumentParser(description="Export FunASR components to ONNX.")
    parser.add_argument(
        "--component", choices=["asr", "vad", "punc", "all"], default="all"
    )
    ng_base = os.environ.get("ASR_BASE") or os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )
    parser.add_argument(
        "--pytorch-model-dir",
        default=os.environ.get("PYTORCH_MODEL_DIR", os.path.join(ng_base, "models-pytorch")),
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("ONNX_MODEL_DIR", os.path.join(ng_base, "models-onnx")),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--opset", type=int, default=14, help="opset for VAD/PUNC")
    parser.add_argument(
        "--asr-opset", type=int, default=14, help="opset for ASR (14 or 16; 12 fallback)"
    )
    args = parser.parse_args()

    names = ["asr", "vad", "punc"] if args.component == "all" else [args.component]
    for name in names:
        export_component(name, MODEL_IDS[name], args)
    print("====> ONNX export finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
