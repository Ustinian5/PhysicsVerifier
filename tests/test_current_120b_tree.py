import pytest

from rule_framework import current_120b_tree as current
from rule_framework import verified_resume as vr


def test_unpublished_and_historical_releases_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        current.current_catalog(tmp_path)
    for sha in current.LEGACY_CATALOGS:
        vr.atomic(tmp_path / 'latest_120b_tree.json',
                  dict(accepted=True, reference_profile=current.PROFILE, catalog_sha256=sha))
        with pytest.raises(ValueError, match='Historical'):
            current.current_catalog(tmp_path)


def test_current_tree_requires_matching_profile_and_content(tmp_path):
    src = tmp_path / 'catalog.json'
    vr.atomic(src, {'domains': []})
    sha = vr.sha(src)
    target = tmp_path / '120b_reference' / (sha + '.json')
    target.parent.mkdir()
    src.rename(target)
    manifest = tmp_path / 'latest_120b_tree.json'
    for profile, accepted in (('label_only', True), (current.PROFILE, False)):
        vr.atomic(manifest, dict(reference_profile=profile, accepted=accepted, catalog_sha256=sha))
        with pytest.raises(ValueError, match='Unaccepted'):
            current.current_catalog(tmp_path)
    vr.atomic(manifest, dict(reference_profile=current.PROFILE, accepted=True, catalog_sha256=sha))
    assert current.current_catalog(tmp_path) == target
    vr.atomic(target, {'domains': [{}]})
    with pytest.raises(ValueError, match='changed'):
        current.current_catalog(tmp_path)
