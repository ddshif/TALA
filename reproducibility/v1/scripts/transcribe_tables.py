"""Extract selected arXiv v1 tables into versioned, machine-readable CSVs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from bs4 import BeautifulSoup


PAPER = "https://arxiv.org/html/2611.39694v1"
CS9 = ["lambada_openai", "lambada_standard", "hellaswag", "piqa", "winogrande",
       "arc_easy", "arc_challenge", "sciq", "mmlu_continuation"]
NIAH6 = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
         "niah_multivalue", "niah_multiquery"]
SUMMARY_SCORES = CS9 + ["cs9_pct", "niah6_pct"]
SPECS = {
    "S4.T1": ("isoflops_selected", 1, ["model", "physical_layers", "unique_params_m",
                                       "validation_nll", *SUMMARY_SCORES]),
    "S4.T2": ("looped_20b_scores", 1, ["model", "training_flops", "kv_compression_x",
                                       "validation_nll", *SUMMARY_SCORES]),
    "S4.T3": ("nonloop_10b_scores", 1, ["model", "training_flops", "kv_compression_x",
                                        "validation_nll", *SUMMARY_SCORES]),
    "A1.T5": ("sharing_span", 1, ["group_span", "base_banks", "unique_params_m",
                                   "training_eflops", "persistent_kv_bytes_per_token", "validation_nll"]),
    "A2.T6": ("looped_20b_resources", 1, ["model", "unique_params_m", "training_eflops",
                                           "kv_bytes_per_token_per_physical_layer", "validation_nll",
                                           "cs9_pct", "niah6_pct", "base", "stage_or_mla", "projection"]),
    "A2.T10": ("published_fit", 1, ["architecture", "allocations", "E", "A", "K",
                                      "alpha", "beta", "H", "gamma"]),
    "A3.T15": ("nonloop_20b_resources", 2, ["model", "unique_params_m", "training_eflops",
                                             "persistent_kv_bytes_per_token", "validation_nll",
                                             "cs9_pct", "niah6_pct"]),
    "A3.T16": ("nonloop_20b_cs9", 1, ["model", *CS9, "cs9_pct"]),
    "A3.T17": ("nonloop_20b_niah6", 1, ["model", *NIAH6, "niah6_pct"]),
}


def normalize(node):
    for math in node.select("math"):
        math.replace_with(math["alttext"])
    return (node.get_text(" ", strip=True).replace("{\\times}", "\\times")
            .replace("\\times", "×").replace("^{", "^").replace("}", "")
            .replace(" †", "†"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, help="saved official arXiv v1 HTML")
    parser.add_argument("output", type=Path, help="directory for generated CSVs and manifest")
    args = parser.parse_args()
    soup = BeautifulSoup(args.html.read_bytes(), "html.parser")
    if "arXiv:2611.39694v1" not in soup.select_one("#watermark-tr").get_text():
        raise ValueError("expected official arXiv:2611.39694v1 HTML")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "paper": "arXiv:2611.39694v1", "source_kind": "paper_transcribed",
                "rounding": "Published display precision. Task columns are percentages.",
                "files": []}
    for anchor, (name, header_rows, columns) in SPECS.items():
        rows = []
        group = ""
        for row in soup.find(id=anchor).select("tr")[header_rows:]:
            values = [normalize(cell) for cell in row.find_all(["td", "th"], recursive=False)]
            if len(values) == 1:
                group = values[0]
                continue
            if len(values) != len(columns):
                raise ValueError(f"{anchor}: unexpected table layout {values}")
            if name in {"isoflops_selected", "looped_20b_scores", "nonloop_10b_scores", "looped_20b_resources"}:
                values = [group, *values]
            if name == "nonloop_20b_resources":
                values[3] = values[3].replace(",", "")
            for index, field in enumerate(columns, len(values) - len(columns)):
                if field == "training_flops":
                    coefficient, exponent = values[index].split("×10^")
                    values[index] = coefficient + "e" + exponent
                elif field == "kv_compression_x":
                    values[index] = values[index].rstrip("×")
            rows.append(values)
        output = args.output / f"{name}.csv"
        columns = (["paper_group"] if len(rows[0]) > len(columns) else []) + columns
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
        manifest["files"].append({"path": output.name, "rows": len(rows),
                                  "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                                  "source": f"{PAPER}#{anchor}"})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
