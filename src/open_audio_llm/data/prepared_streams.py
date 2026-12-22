"""Prepare CE/replay streams for one trusted job with immutable catalog artifacts."""

import argparse
import hashlib
import json
import pickle
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from audio_data_contract.declarations import declaration_files

from open_audio_llm.data.catalog_dataset import CatalogSwiftDataset, read_data_config
from open_audio_llm.data.catalog_inputs import manifest_paths
from open_audio_llm.data.catalog_sampler import CatalogBatchSampler
from open_audio_llm.data.holdouts import config_holdouts
from open_audio_llm.data_streams import _training_sources


def _files(value):
    if isinstance(value, dict):
        for field in value.values():
            yield from _files(field)
    elif isinstance(value, list):
        for field in value:
            yield from _files(field)
    elif isinstance(value, str) and value.startswith("/") and Path(value).is_file():
        yield Path(value)


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _stat(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def fingerprint(config):
    declarations = set(declaration_files(config["catalog"]))
    registry = (config.get("holdouts") or {}).get("catalog")
    if registry:
        declarations.update(declaration_files(registry))
    files = sorted(declarations | set(_files(config)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        inputs = [(str(path), digest) for path, digest in zip(files, pool.map(_digest, files))]
    identity = [sys.version_info[:2], config, inputs]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def prepare(path, directory, world):
    if world < 1:
        raise ValueError("world size must be positive")
    config = read_data_config(path)
    key = fingerprint(config)
    dataset = CatalogSwiftDataset(config, message_format="qwen3_asr")
    resolver = dataset.resolver
    holdouts = dataset.holdouts().digest
    files = {
        str(item): _stat(item)
        for _, source in _training_sources(config)
        for item in manifest_paths(resolver.catalog, resolver.roots, source)
    }
    directory.mkdir(mode=0o700)
    digests = {}

    def write(name, value):
        with (directory / name).open("xb") as stream:
            pickle.dump(value, stream, protocol=5)
        digests[name] = _digest(directory / name)

    write("dataset", dataset)
    sampler = CatalogBatchSampler(dataset, world_size=world)
    batches = sampler.global_batches()
    for rank in range(world):
        write(str(rank), (sampler.signature, batches[rank::world]))
    if key != fingerprint(config) or config != read_data_config(path):
        raise ValueError("Catalog inputs changed during preparation")
    if config_holdouts(config, resolver).digest != holdouts:
        raise ValueError("Catalog holdouts changed during preparation")
    manifest = directory / "manifest.json"
    metadata = dict(world=world, key=key, digests=digests, files=files, holdouts=holdouts)
    manifest.write_text(json.dumps(metadata, sort_keys=True))
    return _digest(manifest)


def load(path, rank, world, directory, manifest_sha256):
    """Only use a digest received from the trusted producer, independently of the files."""
    def checked(name, expected):
        payload = (directory / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Prepared stream checksum mismatch: {name}")
        return payload

    metadata = json.loads(checked("manifest.json", manifest_sha256))
    config = read_data_config(path)
    if (metadata["world"] != world or not 0 <= rank < world
            or metadata["key"] != fingerprint(config)
            or any(_stat(item) != stamp for item, stamp in metadata["files"].items())):
        raise ValueError("Prepared stream does not match the current data or world size")
    dataset = pickle.loads(checked("dataset", metadata["digests"]["dataset"]))
    if metadata.get("holdouts") != config_holdouts(config, dataset.resolver).digest:
        raise ValueError("Prepared stream does not match the current holdouts")
    dataset._epoch.share_memory_()
    sampler = CatalogBatchSampler(dataset, rank=rank, world_size=world)
    signature, batches = pickle.loads(checked(str(rank), metadata["digests"][str(rank)]))
    if dataset.config != config or sampler.signature != signature or not batches:
        raise ValueError("Prepared stream sampler mismatch")
    sampler._plan = batches
    return dataset, sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    args = parser.parse_args()
    if args.world_size < 1:
        parser.error("--world-size must be positive")
    params = yaml.safe_load(args.config.read_text())["parameters"]
    if args.directory.exists():
        parser.error("--directory must be a new directory")
    with tempfile.TemporaryDirectory(dir=args.directory.parent) as temporary:
        directory = Path(temporary) / "streams"
        directory.mkdir(mode=0o700)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {name: pool.submit(prepare, params[name + "_data"], directory / name, args.world_size)
                    for name in ("ce", "replay")}
            digests = {name: job.result() for name, job in jobs.items()}
        directory.rename(args.directory)
    print(json.dumps(digests))


if __name__ == "__main__":
    main()
