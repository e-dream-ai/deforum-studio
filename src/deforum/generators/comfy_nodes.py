from __future__ import annotations

import argparse
import configparser
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CustomNode:
    url: str
    commit: str
    required: bool = True

    @property
    def name(self) -> str:
        return self.url.rstrip("/").rsplit("/", 1)[-1]


IMPACT_PACK = CustomNode(
    'https://github.com/ltdrdata/ComfyUI-Impact-Pack',
    '48d9ce7528f83074b6db7a7b15ef7e88c7134aa5',
)
IMPACT_SUBPACK = CustomNode(
    'https://github.com/ltdrdata/ComfyUI-Impact-Subpack',
    'a82c292d450ee21a63c28a0efddd2179e4a02470',
)
IMPACT_SUBPACK_DIRECTORY = 'impact_subpack'
IMPACT_CONFIG_FILENAME = 'impact-pack.ini'
IMPACT_CONFIG: Dict[str, str] = {
    'dependency_version': '20',
    'mmdet_skip': 'True',
    'sam_editor_cpu': 'False',
    'sam_editor_model': 'sam_vit_b_01ec64.pth',
    'disable_gpu_opencv': 'True',
}
SKIP_MODEL_DOWNLOAD_MARKER = 'skip_download_model'

COMFY_CUSTOM_NODES: Tuple[CustomNode, ...] = (
    IMPACT_PACK,
    CustomNode(
        'https://github.com/XmYx/ComfyUI-Inspire-Pack',
        'd40389f93d6f42b44e0e2f02190a216762d028d8',
    ),
    CustomNode(
        'https://github.com/shiimizu/ComfyUI_smZNodes',
        'a1627ce2ade31822694d82aa9600a4eff0f99d69',
    ),
    CustomNode(
        'https://github.com/gameltb/ComfyUI_stable_fast',
        'c0327e6f076bd8a36e3c29f3594025c76cf9beae',
        required=False,
    ),
    CustomNode(
        'https://github.com/cubiq/ComfyUI_IPAdapter_plus',
        '20125bf9394b1bc98ef3228277a31a3a52c72fc2',
        required=False,
    ),
)


def _git(directory: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ['git', '-C', str(directory), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    return completed.stdout.strip()


def _checked_out_commit(directory: Path) -> Optional[str]:
    if not (directory / '.git').exists():
        return None
    try:
        return _git(directory, 'rev-parse', 'HEAD')
    except subprocess.CalledProcessError:
        return None


def checkout_pinned(node: CustomNode, directory: Path) -> None:
    if _checked_out_commit(directory) == node.commit:
        return
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"{directory} exists but is not at commit {node.commit}")

    directory.mkdir(parents=True, exist_ok=True)
    _git(directory, 'init', '--quiet')
    _git(directory, 'remote', 'add', 'origin', node.url)
    _git(directory, 'fetch', '--quiet', '--depth', '1', 'origin', node.commit)
    _git(directory, 'checkout', '--quiet', '--detach', 'FETCH_HEAD')


def prepare_impact_pack(custom_nodes_directory: Path) -> None:
    impact_directory = custom_nodes_directory / IMPACT_PACK.name
    checkout_pinned(IMPACT_SUBPACK, impact_directory / IMPACT_SUBPACK_DIRECTORY)

    parser = configparser.ConfigParser()
    parser['default'] = IMPACT_CONFIG
    with (impact_directory / IMPACT_CONFIG_FILENAME).open('w', encoding='utf-8') as handle:
        parser.write(handle)

    (custom_nodes_directory / SKIP_MODEL_DOWNLOAD_MARKER).touch()


def install_prebuilt_nodes(
    comfy_path: Path,
    nodes: Sequence[CustomNode] = COMFY_CUSTOM_NODES,
) -> None:
    custom_nodes_directory = comfy_path / 'custom_nodes'
    if not custom_nodes_directory.is_dir():
        raise FileNotFoundError(f"{custom_nodes_directory} is not a ComfyUI custom nodes directory")

    for node in nodes:
        checkout_pinned(node, custom_nodes_directory / node.name)
        print(f"Installed custom node '{node.name}' at {node.commit}")

    if IMPACT_PACK in nodes:
        prepare_impact_pack(custom_nodes_directory)
        print(f"Prepared '{IMPACT_PACK.name}' with its subpack at {IMPACT_SUBPACK.commit}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install the pinned ComfyUI custom nodes ahead of time, for use with COMFY_AUTO_INSTALL=false.",
    )
    parser.add_argument('--comfy-path', type=Path, required=True)
    parser.add_argument('--required-only', action='store_true')
    args = parser.parse_args()

    nodes = tuple(
        node for node in COMFY_CUSTOM_NODES
        if node.required or not args.required_only
    )
    install_prebuilt_nodes(args.comfy_path, nodes)


if __name__ == '__main__':
    main()
