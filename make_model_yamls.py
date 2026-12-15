#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create reviewer-response model YAMLs from the repository's YOLO11 YAML.

The script edits only backbone layer index 6 (P4/16).  It does not assume a
hard-coded copy of the architecture: the source YAML remains the authority.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


VARIANTS = {
    "pmf_full": "pmf_full",
    "pmf_full_only": "pmf_full_only",
    "pmf_pool4_only": "pmf_pool4_only",
    "pmf_pool8_only": "pmf_pool8_only",
    "pmf_pre_upsample": "pmf_pre_upsample",
    "pmf_replicate_padding": "pmf_replicate_padding",
    "pmf_identity_activation": "pmf_identity_activation",
    "pmf_silu_activation": "pmf_silu_activation",
    "pmf_fixed_weights": "pmf_fixed_weights",
    "pmf_alpha_one": "pmf_alpha_one",
    "pmf_residual_bypass": "pmf_residual_bypass",
    "pmf_residual_delete": "pmf_residual_delete",
    "attention": "attention",
    "sppf": "sppf",
    "ghost": "ghost",
    "plain_residual": "plain_residual",
    "equal_mac_c3k2": "equal_mac_8",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-yaml", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layer", type=int, default=6)
    return parser.parse_args()


def tagged_c3k2_args(source_args, variant: str):
    """Fill C3k2's optional arguments and append the dispatch tag."""
    values = list(source_args)
    if not values:
        raise ValueError("C3k2 layer has no c2 argument")
    c2 = values[0]
    c3k = values[1] if len(values) > 1 else False
    e = values[2] if len(values) > 2 else 0.5
    g = values[3] if len(values) > 3 else 1
    shortcut = values[4] if len(values) > 4 else True
    return [c2, c3k, e, g, shortcut, variant]


def main() -> None:
    args = parse_args()
    data = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))
    backbone = data.get("backbone")
    if not isinstance(backbone, list) or len(backbone) <= args.layer:
        raise ValueError("YAML has no backbone layer %d" % args.layer)
    original = backbone[args.layer]
    if len(original) != 4 or original[2] != "C3k2":
        raise ValueError(
            "Expected backbone[%d] to be the submitted P4/16 C3k2 layer, got %r"
            % (args.layer, original)
        )

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    original_args = list(original[3])

    for name, variant_tag in VARIANTS.items():
        payload = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))
        payload["backbone"][args.layer][2] = "C3k2"
        payload["backbone"][args.layer][3] = tagged_c3k2_args(original_args, variant_tag)
        target = args.out / ("yolo11n_%s.yaml" % name)
        target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        manifest[name] = {
            "path": str(target),
            "module": "C3k2Dispatch",
            "variant_tag": variant_tag,
            "args": payload["backbone"][args.layer][3],
        }

    backbone_source = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))["backbone"]
    c3k2_indices = [index for index, layer in enumerate(backbone_source) if len(layer) == 4 and layer[2] == "C3k2"]
    if len(c3k2_indices) < 3:
        raise ValueError("Expected at least three backbone C3k2 stages, found %s" % c3k2_indices)
    placement_layers = c3k2_indices[:3]
    placement_specs = {
        "pmf_p2_only": [placement_layers[0]],
        "pmf_p3_only": [placement_layers[1]],
        "pmf_p4_only": [placement_layers[2]],
        "pmf_all_backbone": placement_layers,
    }
    for name, indices in placement_specs.items():
        payload = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))
        for index in indices:
            if payload["backbone"][index][2] != "C3k2":
                raise ValueError("Layer %d is not C3k2" % index)
            payload["backbone"][index][2] = "C3k2"
            payload["backbone"][index][3] = tagged_c3k2_args(
                payload["backbone"][index][3], "pmf_full"
            )
        target = args.out / ("yolo11n_%s.yaml" % name)
        target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        manifest[name] = {
            "path": str(target),
            "module": "C3k2Dispatch",
            "variant_tag": "pmf_full",
            "backbone_layers": indices,
        }

    payload = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))
    target = args.out / "yolo11n_submitted.yaml"
    target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    manifest["submitted"] = {"path": str(target), "module": original[2], "args": original_args}
    manifest["_meta"] = {
        "base_yaml": str(args.base_yaml.resolve()),
        "p2_p3_p4_backbone_layers": placement_layers,
    }

    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

