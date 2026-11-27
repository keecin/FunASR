#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

import torch

from funasr.register import tables


class ContextualEmbedderExport(torch.nn.Module):
    def __init__(
        self,
        model,
        max_seq_len=512,
        feats_dim=560,
        **kwargs,
    ):
        """Initialize ContextualEmbedderExport.
        
            Args:
                model: Model instance or model name.
                max_seq_len: TODO.
                feats_dim: Size/dimension parameter.
                **kwargs: Additional keyword arguments.
            """
        super().__init__()
        self.embedding = model.decoder.embed  # model.bias_embed
        model.bias_encoder.batch_first = False
        self.bias_encoder = model.bias_encoder
        # Optional: export the selected last-step hotword embedding (matches
        # calc_predictor) instead of the full LSTM sequence.
        self.bias_select_last = bool(kwargs.get("bias_select_last", False))
        # Static inner dim (int) for export. Deriving it from hw_embed.shape
        # makes the exported output's last dimension dynamic, which npu_ge
        # cannot map back to an input dim (e.g. Ifhw_embed_dim_1 have not find).
        hid = getattr(model.bias_encoder, "hidden_size", None)
        if isinstance(hid, int):
            # A bidirectional LSTM doubles the output feature dim; account for it
            # so the exported/static hidden dim matches hw_embed's real D.
            if getattr(model.bias_encoder, "bidirectional", False):
                hid *= 2
        else:
            emb = getattr(getattr(model, "decoder", None), "embed", None)
            hid = getattr(emb, "embedding_dim", None)
        self.output_dim = hid if isinstance(hid, int) else None

    def forward(self, hotword, hotword_lengths=None):
        """Forward pass for training/export.
        
            Args:
                hotword: Hotword token ids, shape (num_hotwords, max_len).
                hotword_lengths: Real token length per hotword (used when
                    bias_select_last is enabled).
            """
        hotword = self.embedding(hotword).transpose(0, 1)  # batch second: [L, K, D]
        hw_embed, (_, _) = self.bias_encoder(hotword)
        if getattr(self, "bias_select_last", False):
            # Select the last real step per hotword -> [num_hotwords, D].
            # Use gather (not dynamic arange) to stay export/runtime friendly.
            # Hotword lengths are >= 1 by convention (the feature extractor uses
            # max(1, len(ids)) per hotword), so clamp(min=1) matches the runtime
            # calc_predictor selection hw_embed[length - 1].
            idx = (hotword_lengths.long().clamp(min=1) - 1).view(1, -1, 1)
            # Expand with a static Python int for D so the exported output keeps
            # a static last dim (512). Otherwise the tracer derives D from
            # hw_embed.shape and emits a dynamic dim (Ifhw_embed_dim_1), which
            # the npu_ge backend cannot map to an input dim.
            if self.output_dim is not None:
                idx = idx.expand(1, -1, self.output_dim)
            else:
                idx = idx.expand(1, hw_embed.shape[1], hw_embed.shape[2])
            return torch.gather(hw_embed, 0, idx).squeeze(0)
        return hw_embed

    def export_dummy_inputs(self):
        """Export dummy inputs."""
        hotword = torch.tensor(
            [
                [10, 11, 12, 13, 14, 10, 11, 12, 13, 14],
                [100, 101, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [10, 11, 12, 13, 14, 10, 11, 12, 13, 14],
                [100, 101, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        # hotword_length = torch.tensor([10, 2, 1], dtype=torch.int32)
        if getattr(self, "bias_select_last", False):
            hotword_lengths = torch.tensor([10, 2, 1, 10, 2, 1], dtype=torch.int64)
            return (hotword, hotword_lengths)
        return hotword

    def export_input_names(self):
        """Export input names."""
        if getattr(self, "bias_select_last", False):
            return ["hotword", "hotword_lengths"]
        return ["hotword"]

    def export_output_names(self):
        """Export output names."""
        return ["hw_embed"]

    def export_dynamic_axes(self):
        """Export dynamic axes."""
        if getattr(self, "bias_select_last", False):
            # Output is [num_hotwords, D]
            return {
                "hotword": {0: "num_hotwords"},
                "hotword_lengths": {0: "num_hotwords"},
                "hw_embed": {0: "num_hotwords"},
            }
        return {
            "hotword": {
                0: "num_hotwords",
            },
            "hw_embed": {
                1: "num_hotwords",
            },
        }

    def export_name(self):
        """Export name."""
        return "model_eb.onnx"


def export_rebuild_model(model, **kwargs):
    """Export rebuild model.
    
        Args:
            model: Model instance or model name.
            **kwargs: Additional keyword arguments.
        """
    model.device = kwargs.get("device")
    is_onnx = kwargs.get("type", "onnx") == "onnx"
    encoder_class = tables.encoder_classes.get(kwargs["encoder"] + "Export")
    model.encoder = encoder_class(model.encoder, onnx=is_onnx)

    predictor_class = tables.predictor_classes.get(kwargs["predictor"] + "Export")
    model.predictor = predictor_class(model.predictor, onnx=is_onnx)

    # before decoder convert into export class
    embedder_class = ContextualEmbedderExport
    embedder_model = embedder_class(model, onnx=is_onnx, **kwargs)

    decoder_class = tables.decoder_classes.get(kwargs["decoder"] + "Export")
    model.decoder = decoder_class(model.decoder, onnx=is_onnx)

    seaco_decoder_class = tables.decoder_classes.get(kwargs["seaco_decoder"] + "Export")
    model.seaco_decoder = seaco_decoder_class(model.seaco_decoder, onnx=is_onnx)

    from funasr.utils.torch_function import sequence_mask

    model.make_pad_mask = sequence_mask(kwargs["max_seq_len"], flip=False)

    from funasr.utils.torch_function import sequence_mask

    model.make_pad_mask = sequence_mask(kwargs["max_seq_len"], flip=False)
    model.feats_dim = 560
    model.NOBIAS = 8377

    import copy
    import types

    backbone_model = copy.copy(model)

    # backbone
    backbone_model.forward = types.MethodType(export_backbone_forward, backbone_model)
    backbone_model.export_dummy_inputs = types.MethodType(
        export_backbone_dummy_inputs, backbone_model
    )
    backbone_model.export_input_names = types.MethodType(
        export_backbone_input_names, backbone_model
    )
    backbone_model.export_output_names = types.MethodType(
        export_backbone_output_names, backbone_model
    )
    backbone_model.export_dynamic_axes = types.MethodType(
        export_backbone_dynamic_axes, backbone_model
    )
    
    embedder_model.export_name = "model_eb"
    backbone_model.export_name = "model"

    return backbone_model, embedder_model


def export_backbone_forward(
    self,
    speech: torch.Tensor,
    speech_lengths: torch.Tensor,
    bias_embed: torch.Tensor,
    # lmbd: float,
):
    # a. To device
    """Export backbone forward.
    
        Args:
            speech: Speech audio tensor, shape (batch, time).
            speech_lengths: Length of each speech sample.
            bias_embed: TODO.
        """
    batch = {"speech": speech, "speech_lengths": speech_lengths}

    enc, enc_len = self.encoder(**batch)
    mask = self.make_pad_mask(enc_len, max_seq_len=enc.size(1))[:, None, :]
    pre_acoustic_embeds, pre_token_length, alphas, pre_peak_index = self.predictor(enc, mask)
    pre_token_length = pre_token_length.floor().type(torch.int32)

    decoder_out, decoder_hidden, _ = self.decoder(
        enc, enc_len, pre_acoustic_embeds, pre_token_length, return_hidden=True, return_both=True
    )
    decoder_out = torch.log_softmax(decoder_out, dim=-1)
    # seaco forward
    B, N, D = bias_embed.shape
    _contextual_length = torch.ones(B) * N

    # ASF
    hotword_scores = self.seaco_decoder.forward_asf6(
        bias_embed, _contextual_length, decoder_hidden, pre_token_length
    )
    hotword_scores = hotword_scores[0].sum(0).sum(0)
    # _ = self.decoder2(bias_embed, _contextual_length, decoder_hidden, pre_token_length)
    # hotword_scores = self.decoder2.model.decoders[-1].attn_mat[0][0].sum(0).sum(0)
    dec_filter = torch.sort(hotword_scores, descending=True)[1][:51]
    contextual_info = bias_embed[:, dec_filter]
    num_hot_word = contextual_info.shape[1]
    _contextual_length = torch.Tensor([num_hot_word]).int().repeat(B).to(enc.device)

    # again
    cif_attended, _ = self.seaco_decoder(
        contextual_info, _contextual_length, pre_acoustic_embeds, pre_token_length
    )
    dec_attended, _ = self.seaco_decoder(
        contextual_info, _contextual_length, decoder_hidden, pre_token_length
    )
    merged = cif_attended + dec_attended
    dha_output = self.hotword_output_layer(merged)
    dha_pred = torch.log_softmax(dha_output, dim=-1)
    # merging logits
    dha_ids = dha_pred.max(-1)[-1]
    dha_mask = (dha_ids == self.NOBIAS).int().unsqueeze(-1)
    decoder_out = decoder_out * dha_mask + dha_pred * (1 - dha_mask)

    # get predicted timestamps
    us_alphas, us_cif_peak = self.predictor.get_upsample_timestmap(enc, mask, pre_token_length)
    
    return decoder_out, pre_token_length, us_alphas, us_cif_peak


def export_backbone_dummy_inputs(self):
    """Export backbone dummy inputs."""
    speech = torch.randn(2, 30, self.feats_dim)
    speech_lengths = torch.tensor([15, 30], dtype=torch.int32)
    bias_embed = torch.randn(2, 1, 512)
    return (speech, speech_lengths, bias_embed)


def export_backbone_input_names(self):
    """Export backbone input names."""
    return ["speech", "speech_lengths", "bias_embed"]


def export_backbone_output_names(self):
    """Export backbone output names."""
    return ["logits", "token_num", "us_alphas", "us_cif_peak"]


def export_backbone_dynamic_axes(self):
    """Export backbone dynamic axes."""
    return {
        "speech": {0: "batch_size", 1: "feats_length"},
        "speech_lengths": {
            0: "batch_size",
        },
        "bias_embed": {0: "batch_size", 1: "num_hotwords"},
        "logits": {0: "batch_size", 1: "logits_length"},
        "pre_acoustic_embeds": {1: "feats_length1"},
        "us_alphas": {0: "batch_size", 1: "alphas_length"},
        "us_cif_peak": {0: "batch_size", 1: "alphas_length"},
    }

