"""Acquire original PlantVillage photos and freeze a QUICK-anchored FULL split."""
import hashlib
import json
import os
import random
import re
import shutil
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageOps

SEED = 42
PUBLISHED_IMAGES = 54306
SOURCE = "abdallahalidev/plantvillage-dataset"
SPLITS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SUFFIXES = {".jpg", ".jpeg", ".png"}
UUID_PREFIX = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}___", re.I)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(path.read_bytes())


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_bytes(path, data, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Immutable file differs: {path}")
        return
    pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    with pending.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    pending.replace(path)


def write_json(path, value, *, immutable=False):
    atomic_bytes(path, json_bytes(value), immutable=immutable)


def discover_color(root, class_names):
    root = Path(root).resolve(strict=True)
    candidates = ([root] if root.name.lower() == "color" else []) + list(root.rglob("color"))
    matches = [
        path for path in candidates if path.is_dir()
        and {item.name for item in path.iterdir() if item.is_dir()} == set(class_names)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one original color folder with the frozen classes under {root}; found {len(matches)}.")
    return matches[0]


def extract_color_archive(archive, scratch, class_names):
    archive = Path(archive).resolve(strict=True)
    checksum = file_sha256(archive)
    target = scratch / f"kaggle-{checksum[:16]}" / "color"
    marker = target.parent / "ready.json"
    if marker.is_file():
        return discover_color(target, class_names), checksum
    with ZipFile(archive) as content:
        roots = defaultdict(dict)
        for item in content.infolist():
            p = PurePosixPath(item.filename)
            parts = p.parts
            if (len(parts) < 3 or parts[-3].casefold() != "color" or parts[-2] not in class_names
                    or p.suffix.lower() not in SUFFIXES or item.is_dir()):
                continue
            if p.is_absolute() or ".." in parts or any(c in p.name for c in "\\:"):
                raise ValueError(f"Unsafe dataset archive member: {item.filename}")
            relative = "/".join(parts[-2:])
            found = roots[parts[:-2]]
            if relative in found:
                raise ValueError(f"Duplicate archive member: {relative}")
            found[relative] = item
        candidates = [items for items in roots.values() if {p.split("/", 1)[0] for p in items} == set(class_names)]
        if len(candidates) != 1:
            raise ValueError("The dataset ZIP does not contain exactly one complete original color tree.")
        for relative, item in sorted(candidates[0].items()):
            output = target / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            with content.open(item) as source, output.open("wb") as out:
                shutil.copyfileobj(source, out)
        write_json(marker, {"archive_sha256": checksum, "files": len(candidates[0])})
    return target, checksum


def acquire_dataset(scratch, class_names, *, archive="", color_root=""):
    if archive and color_root:
        raise ValueError("Choose one dataset input.")
    if archive:
        root, checksum = extract_color_archive(archive, scratch, class_names)
        provenance = {"provider": "Kaggle archive", "identifier": SOURCE, "archive_sha256": checksum}
    elif color_root:
        root = discover_color(color_root, class_names)
        provenance = {"provider": "Local original color mirror", "identifier": SOURCE}
    else:
        os.environ.setdefault("KAGGLEHUB_CACHE", str(scratch / "kagglehub"))
        import kagglehub
        downloaded = Path(kagglehub.dataset_download(SOURCE))
        root = discover_color(downloaded, class_names)
        provenance = {"provider": "KaggleHub", "identifier": SOURCE, "source_version": downloaded.name}
    return root, provenance


def inspect_rgb(path):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


class Groups:
    def __init__(self):
        self.parents = {}

    def root(self, tag):
        path = []
        while tag in self.parents:
            path.append(tag)
            tag = self.parents[tag]
        for child in path:
            self.parents[child] = tag
        return tag

    def join(self, left, right):
        a, b = sorted((self.root(left), self.root(right)))
        if a != b:
            self.parents[b] = a


def source_leaf_ids(path, class_id, leaf_map):
    stem = UUID_PREFIX.sub("", Path(path).stem).strip().casefold()
    return sorted({"leaf:" + leaf_id for leaf_id in leaf_map.get(stem, [])
                   if leaf_id.partition(":::")[0].casefold() == class_id.casefold()})


def deduplicate(raw, quick_rows):
    """Join decoded duplicates, documented leaves and old QUICK group identifiers."""
    quick = {row["path"]: row for row in quick_rows}
    by_digest = defaultdict(list)
    groups = Groups()
    for row in raw:
        tag = "pixels:" + row["sha256_rgb"]
        for leaf in row["leaf_ids"]:
            groups.join(tag, leaf)
        if row["path"] in quick:
            old = quick[row["path"]]
            if (row["class_id"], row["sha256_rgb"]) != (old["class_id"], old["sha256_rgb"]):
                raise ValueError(f"QUICK image changed: {row['path']}")
            groups.join(tag, "quick:" + old["group"])
        by_digest[row["sha256_rgb"]].append(row)

    if set(quick) - {row["path"] for row in raw}:
        missing = sorted(set(quick) - {row["path"] for row in raw})
        raise ValueError(f"{len(missing)} QUICK images are missing or unreadable. First: {missing[0]}")

    labels, leaves, pins = defaultdict(set), defaultdict(set), defaultdict(set)
    cross_label = {digest for digest, rows in by_digest.items() if len({r["class_id"] for r in rows}) > 1}
    conflicts = {groups.root("pixels:" + digest) for digest in cross_label}
    for digest, rows in by_digest.items():
        group = groups.root("pixels:" + digest)
        for row in rows:
            labels[group].add(row["class_id"])
            leaves[group].update(row["leaf_ids"])
            old = quick.get(row["path"])
            if old:
                pins[group].add(old["split"])
    conflicts.update(group for group, names in labels.items() if len(names) > 1)
    incompatible = sorted(group for group, split in pins.items() if len(split) > 1 or group in conflicts)
    if incompatible:
        raise ValueError(f"QUICK pins conflict with known grouping or labels; review {incompatible[0]}.")

    retained, duplicate_count, conflict_images = [], 0, 0
    for digest, rows in sorted(by_digest.items()):
        group = groups.root("pixels:" + digest)
        if group in conflicts:
            conflict_images += len(rows)
            continue
        pinned = [row for row in rows if row["path"] in quick]
        if len(pinned) > 1:
            raise ValueError(f"Multiple frozen QUICK representatives for {digest}.")
        representative = pinned[0] if pinned else min(rows, key=lambda row: row["path"])
        old = quick.get(representative["path"])
        duplicate_count += len(rows) - 1
        retained.append({
            "path": representative["path"], "class_id": representative["class_id"], "sha256_rgb": digest,
            "group": group, "source_leaf_mapped": bool(leaves[group]), "source_leaf_ids": sorted(leaves[group]),
            "quick_split": old["split"] if old else None, "quick_group_seen": bool(pins[group]),
            "pinned_group_split": next(iter(pins[group])) if pins[group] else None,
        })
    return retained, {"exact_duplicates_removed": duplicate_count, "conflicting_group_images_removed": conflict_images,
                      "cross_label_duplicate_hashes": len(cross_label), "conflicting_groups": len(conflicts)}


def allocate_partitions(records, class_names):
    by_class = defaultdict(lambda: defaultdict(list))
    for row in records:
        by_class[row["class_id"]][row["group"]].append(row)
    assigned = []
    rng = random.Random(SEED)
    for label in class_names:
        batches = by_class[label]
        total = sum(map(len, batches.values()))
        targets = {split: total * fraction for split, fraction in SPLITS.items()}
        counts = Counter()
        free = []
        for group in sorted(batches):
            batch = batches[group]
            pin = batch[0]["pinned_group_split"]
            if pin:
                counts[pin] += len(batch)
                assigned.extend({**r, "split": pin} for r in batch)
            else:
                free.append(batch)
        rng.shuffle(free)
        # Reserve documented leaves from every class where QUICK left any such group unused.
        # The reserve uses the remaining target test quota where possible and never splits a group.
        novel = [batch for batch in free if batch[0]["source_leaf_mapped"]]
        novel_budget = min(max(1, round(sum(map(len, novel)) * SPLITS["test"])),
                           max(1, round(targets["test"]) - counts["test"]))
        reserved, reserved_groups = 0, set()
        for batch in novel:
            if reserved >= novel_budget:
                break
            reserved += len(batch)
            reserved_groups.add(batch[0]["group"])
            counts["test"] += len(batch)
            assigned.extend({**r, "split": "test"} for r in batch)
        free = [batch for batch in free if batch[0]["group"] not in reserved_groups]
        free.sort(key=len, reverse=True)
        for batch in free:
            split = max(SPLITS, key=lambda name: targets[name] - counts[name])
            counts[split] += len(batch)
            assigned.extend({**r, "split": split} for r in batch)
    for row in assigned:
        row["shared_test"] = row["quick_split"] == "test"
        row["independent_test"] = row["split"] == "test" and not row["quick_group_seen"] and row["source_leaf_mapped"]
        del row["pinned_group_split"]
    return sorted(assigned, key=lambda row: (row["split"], row["path"]))


def verify_splits(rows, quick_rows, class_names):
    by_path = {row["path"]: row for row in rows}
    if len(by_path) != len(rows) or len({row["sha256_rgb"] for row in rows}) != len(rows):
        raise ValueError("Duplicate representative path or RGB hash in FULL split.")
    groups = {}
    coverage = defaultdict(set)
    for row in rows:
        if groups.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError("A known physical leaf spans partitions.")
        coverage[row["split"]].add(row["class_id"])
    if any(coverage[split] != set(class_names) for split in SPLITS):
        raise ValueError("Each primary partition must contain all frozen classes.")
    for quick in quick_rows:
        current = by_path.get(quick["path"])
        if not current or any(current[key] != quick[key] for key in ("split", "class_id", "sha256_rgb")):
            raise ValueError(f"QUICK partition or identity changed: {quick['path']}")
    if {row["path"] for row in rows if row["shared_test"]} != {r["path"] for r in quick_rows if r["split"] == "test"}:
        raise ValueError("The shared test subset is not the exact frozen QUICK test partition.")


def build_full_dataset(color_root, quick_bundle, leaf_map_path, provenance, work, *, workers=8):
    quick_data = quick_bundle / "dataset"
    quick_manifest_path = quick_data / "split_manifest.json"
    quick_rows = read_json(quick_manifest_path)
    quick_metadata = read_json(quick_data / "dataset_metadata.json")
    class_names = read_json(quick_bundle / "models/custom_cnn/class_names.json")
    quick_hash = file_sha256(quick_manifest_path)
    if (quick_hash != quick_metadata["split_sha256"] or class_names != quick_metadata["class_names"]
            or len(set(class_names)) != 38 or len({name.split("___")[0] for name in class_names}) != 14):
        raise ValueError("Invalid QUICK reference manifest or class index.")
    leaf_map = read_json(leaf_map_path)
    paths = sorted(path for label in class_names for path in (color_root / label).iterdir()
                   if path.is_file() and path.suffix.lower() in SUFFIXES)
    raw_counts = Counter(p.parent.name for p in paths)
    decoded, unreadable = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for p, digest in zip(paths, pool.map(inspect_rgb, paths)):
            path = p.relative_to(color_root).as_posix()
            if digest is None:
                unreadable.append(path)
            else:
                decoded.append({"path": path, "class_id": p.parent.name, "sha256_rgb": digest,
                                "leaf_ids": source_leaf_ids(path, p.parent.name, leaf_map)})
    clean, exclusions = deduplicate(decoded, quick_rows)
    rows = allocate_partitions(clean, class_names)
    verify_splits(rows, quick_rows, class_names)
    payload = json_bytes(rows)
    split_sha = hashlib.sha256(payload).hexdigest()
    experiment_id = "full-" + split_sha[:16]
    experiment = work / experiment_id
    dataset = experiment / "bundle" / "dataset"
    count_split = Counter(row["split"] for row in rows)
    subset_counts = {key: sum(row[flag] for row in rows)
                     for key, flag in (("shared_test", "shared_test"), ("independent_test", "independent_test"))}
    independent = [row for row in rows if row["independent_test"]]
    class_splits = Counter((row["class_id"], row["split"]) for row in rows)
    strata = [{
        "class_id": label, "raw": raw_counts[label],
        "valid_distinct": sum(class_splits[label, split] for split in SPLITS),
        **{split: class_splits[label, split] for split in SPLITS},
    } for label in class_names]
    metadata = {
        "experiment_id": experiment_id, "mode": "FULL", "research_schema_version": 4,
        "benchmark_images": PUBLISHED_IMAGES, "raw_images": len(paths), "valid_images": len(decoded),
        "selected_images": len(rows), "invalid_images": len(unreadable), "unreadable_paths": unreadable,
        "excluded_images": len(paths) - len(rows), **exclusions,
        "species_count": 14, "class_count": 38, "class_names": class_names, "split_counts": dict(count_split),
        "split_sha256": split_sha, "quick_split_sha256": quick_hash, "quick_experiment_id": quick_metadata["experiment_id"],
        "quick_assignments_preserved": len(quick_rows), "test_subsets": subset_counts,
        "independent_test_classes": sorted({row["class_id"] for row in independent}),
        "independent_test_groups": len({row["group"] for row in independent}),
        "selected_images_with_source_leaf_id": sum(r["source_leaf_mapped"] for r in rows),
        "grouping_limit": "Groups without reliable metadata are linked by exact decoded RGB duplicates only.",
        "official_leaf_map_sha256": file_sha256(leaf_map_path), "provenance": provenance,
        "published_minus_downloaded_color": PUBLISHED_IMAGES - len(paths),
    }
    # The same image tree through different acquisition methods yields the same frozen split.
    if (dataset / "dataset_metadata.json").is_file():
        prior = read_json(dataset / "dataset_metadata.json")
        metadata["provenance"] = prior["provenance"]
    atomic_bytes(dataset / "split_manifest.json", payload, immutable=True)
    write_json(dataset / "dataset_metadata.json", metadata, immutable=True)
    write_json(dataset / "class_distribution.json", strata, immutable=True)
    write_json(dataset / "training_config.json", {
        "protocol": "agrovision-full-phase4-v1", "seed": SEED, "target_fractions": SPLITS,
        "preserve_quick_assignments": True, "image_size": [224, 224],
        "independent_test": "Documented physical leaf groups absent from every QUICK partition",
        "selection": "Validation loss within each stage; validation macro F1 between stages",
    }, immutable=True)
    samples_dir = dataset / "samples"
    samples_dir.mkdir(exist_ok=True)
    samples = []
    for i, row in enumerate([next(r for r in rows if r["class_id"] == label and r["shared_test"]) for label in class_names]):
        filename = f"leaf-{i:02}{Path(row['path']).suffix.lower()}"
        atomic_bytes(samples_dir / filename, (color_root / row["path"]).read_bytes(), immutable=True)
        samples.append({"filename": filename, "class_id": row["class_id"], "source": row["path"]})
    write_json(dataset / "samples.json", samples, immutable=True)
    print(f"{experiment_id}: raw {len(paths):,}; usable {len(rows):,}; split {dict(count_split)}")
    print("Shared and independent test subsets:", subset_counts)
    return experiment, rows, metadata
