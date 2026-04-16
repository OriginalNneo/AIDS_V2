"""
breakdown_phones.py
-------------------
Reads each phone datasheet JSON from ../phone_datasheets/ and writes:
  - One master index:  RAGS_Creation/index.md
  - Per-phone folder:  RAGS_Creation/<PhoneName>/
      - overview.md
      - network.md
      - body.md
      - display.md
      - platform.md
      - memory.md
      - camera.md
      - sound.md
      - connectivity.md
      - sensors_features.md
      - battery.md
      - misc.md
      - tests.md

Each file is self-contained with a header, bullet breakdown, and links
back to sibling files — ready to be fed into a RAG vector store.
"""

import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).parent          # RAGS_Creation/
DATASHEET_DIR = SCRIPT_DIR.parent / "phone_datasheets"
OUTPUT_DIR   = SCRIPT_DIR                     # write inside RAGS_Creation/

# ---------------------------------------------------------------------------
# Section key groups  (datasheet key prefix → section filename)
# ---------------------------------------------------------------------------
SECTION_MAP = {
    "Network":          "network",
    "Launch":           "launch",
    "Body":             "body",
    "Display":          "display",
    "Platform":         "platform",
    "Memory":           "memory",
    "Main Camera":      "camera",
    "Selfie Camera":    "camera",
    "Sound":            "sound",
    "Comms":            "connectivity",
    "Features":         "sensors_features",
    "Battery":          "battery",
    "Misc":             "misc",
    "Tests":            "tests",
}

# Human-readable section titles
SECTION_TITLES = {
    "network":          "Network & Connectivity Bands",
    "launch":           "Launch & Availability",
    "body":             "Body & Build Quality",
    "display":          "Display",
    "platform":         "Platform & Chipset",
    "memory":           "Memory & Storage",
    "camera":           "Camera System",
    "sound":            "Sound",
    "connectivity":     "Wireless Connectivity",
    "sensors_features": "Sensors & Special Features",
    "battery":          "Battery & Charging",
    "misc":             "Miscellaneous",
    "tests":            "Benchmark & Test Results",
}

ALL_SECTIONS = list(SECTION_TITLES.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def slug(name: str) -> str:
    """Filesystem-safe folder name."""
    return name.replace(" ", "_").replace("/", "-")


def group_fields(data: dict) -> dict[str, dict]:
    """Partition datasheet fields into section buckets."""
    sections: dict[str, dict] = {s: {} for s in ALL_SECTIONS}
    for key, value in data.items():
        if " | " not in key:
            continue
        prefix, subkey = key.split(" | ", 1)
        section = SECTION_MAP.get(prefix)
        if section:
            sections[section][f"{prefix} | {subkey}"] = value
    return sections


def nav_links(phone_slug: str, current: str) -> str:
    """Return a markdown nav bar linking to all sibling sections."""
    links = []
    for sec in ALL_SECTIONS:
        if sec == current:
            links.append(f"**{SECTION_TITLES[sec]}**")
        else:
            links.append(f"[{SECTION_TITLES[sec]}]({sec}.md)")
    links.insert(0, f"[← Overview](overview.md)")
    links.insert(0, f"[⌂ Index](../index.md)")
    return " · ".join(links)


def write_section(phone_name: str, phone_slug: str, section: str,
                  fields: dict, out_dir: Path) -> None:
    """Write a single section markdown file."""
    title = SECTION_TITLES[section]
    nav = nav_links(phone_slug, section)

    lines = [
        f"# {phone_name} — {title}",
        "",
        nav,
        "",
        "---",
        "",
    ]

    if not fields:
        lines.append("_No data available for this section._")
    else:
        for key, value in fields.items():
            # Split "Prefix | Subkey" for cleaner display
            _, subkey = key.split(" | ", 1)
            lines.append(f"- **{subkey}:** {value}")

    lines += ["", "---", "", nav, ""]

    (out_dir / f"{section}.md").write_text("\n".join(lines), encoding="utf-8")


def write_overview(data: dict, phone_slug: str, out_dir: Path) -> None:
    """Write the overview.md file with top-level specs and section links."""
    name         = data.get("name", phone_slug)
    brand        = data.get("brand", "")
    model        = data.get("model", "")
    release_date = data.get("release_date", "")
    nav = nav_links(phone_slug, "overview")

    # Pull a few headline specs for the summary table
    chipset   = data.get("Platform | Chipset", "—")
    display   = data.get("Display | Size", "—")
    disp_type = data.get("Display | Type", "—")
    main_cam  = data.get("Main Camera | Dual") or data.get("Main Camera | Triple", "—")
    battery   = data.get("Battery | Type", "—")
    charging  = data.get("Battery | Charging", "—")
    ram_stor  = data.get("Memory | Internal", "—")
    os_ver    = data.get("Platform | OS", "—")
    ip        = data.get("Body | IP Rating", "—")
    price     = data.get("Misc | Price", "—")

    lines = [
        f"# {name} — Overview",
        "",
        nav,
        "",
        "---",
        "",
        "## Quick Specs",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| Brand | {brand} |",
        f"| Model | {model} |",
        f"| Released | {release_date} |",
        f"| OS | {os_ver} |",
        f"| Chipset | {chipset} |",
        f"| Display | {display} — {disp_type} |",
        f"| Main Camera | {main_cam} |",
        f"| Battery | {battery} |",
        f"| Charging | {charging} |",
        f"| Storage / RAM | {ram_stor} |",
        f"| IP Rating | {ip} |",
        f"| Price | {price} |",
        "",
        "---",
        "",
        "## Sections",
        "",
    ]

    for sec in ALL_SECTIONS:
        lines.append(f"- [{SECTION_TITLES[sec]}]({sec}.md)")

    lines += ["", "---", "", nav, ""]

    (out_dir / "overview.md").write_text("\n".join(lines), encoding="utf-8")


def write_index(phones: list[dict]) -> None:
    """Write the master index.md in RAGS_Creation/."""
    lines = [
        "# Phone Datasheets — RAG Index",
        "",
        "Generated from `phone_datasheets/*.json`.",
        "Each phone is broken into focused component files for retrieval.",
        "",
        "---",
        "",
    ]

    for p in phones:
        name  = p["name"]
        ps    = slug(name)
        brand = p.get("brand", "")
        price = p.get("Misc | Price", "")
        released = p.get("release_date", "")

        lines += [
            f"## [{name}]({ps}/overview.md)",
            "",
            f"**Brand:** {brand} · **Released:** {released} · **Price:** {price}",
            "",
            "| Section | File |",
            "|---------|------|",
        ]
        for sec in ALL_SECTIONS:
            lines.append(f"| {SECTION_TITLES[sec]} | [{sec}.md]({ps}/{sec}.md) |")
        lines += ["", "---", ""]

    (OUTPUT_DIR / "index.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✓ Wrote index.md")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process_datasheet(json_path: Path) -> dict:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    name = data.get("name", json_path.stem)
    ps   = slug(name)

    out_dir = OUTPUT_DIR / ps
    out_dir.mkdir(parents=True, exist_ok=True)

    sections = group_fields(data)

    write_overview(data, ps, out_dir)
    for section, fields in sections.items():
        write_section(name, ps, section, fields, out_dir)

    print(f"  ✓ {name}  →  {ps}/  ({len(ALL_SECTIONS)+1} files)")
    return data


def main():
    json_files = sorted(f for f in DATASHEET_DIR.glob("*.json") if not f.name.startswith("._"))
    if not json_files:
        print(f"No JSON files found in {DATASHEET_DIR}")
        return

    print(f"\nProcessing {len(json_files)} datasheet(s) …\n")
    phones = [process_datasheet(f) for f in json_files]
    write_index(phones)
    print(f"\nDone. Open RAGS_Creation/index.md to browse.\n")


if __name__ == "__main__":
    main()
