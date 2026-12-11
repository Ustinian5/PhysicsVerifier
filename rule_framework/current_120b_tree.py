"""Read the published reference-visible 120B research catalog."""
from pathlib import Path

from rule_framework import verified_resume as vr

DIRECTORY = Path(__file__).resolve().parents[1] / 'catalogs'
PROFILE = 'combined_language_label_context_marking_unit'
LEGACY_CATALOGS = {
    '76ab53f2b97831d267dae24a3fdf3287d33f57ff900f7e1bc74a5dd607dbaf2b',  # no reference
    'a8158df54bb06e557981852d01af33dccc5b887178e92c5b54a5052358e866dd',  # label only
}


def current_catalog(directory=DIRECTORY):
    directory = Path(directory)
    receipt = directory / 'latest_120b_tree.json'
    if not receipt.is_file():
        raise FileNotFoundError('The current reference-visible 120B catalog has not been published')
    release = vr.read(receipt)
    if not release.get('accepted') or release.get('reference_profile') != PROFILE:
        raise ValueError('Unaccepted or reference-incomplete 120B rule tree')
    sha = release['catalog_sha256']
    if sha in LEGACY_CATALOGS:
        raise ValueError('Historical 120B tree cannot be used as the current full-reference release')
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('Invalid catalog digest')
    path = directory / '120b_reference' / (sha + '.json')
    if vr.sha(path) != sha:
        raise ValueError('Published 120B rule tree changed')
    return path


if __name__ == '__main__':
    print(current_catalog())
