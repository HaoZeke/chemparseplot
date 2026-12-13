# SPDX-License-Identifier: MIT
"""Only the conventional eOn job path can be discovered implicitly."""

from chemparseplot.parse.eon.con_io import find_job_corpus


def test_discovery_does_not_create_or_choose_other_archives(tmp_path):
    other = tmp_path / "band.con.corpus"
    other.mkdir()
    assert find_job_corpus(tmp_path) is None
    assert list(tmp_path.iterdir()) == [other]
    job = tmp_path / "readcon.db"
    job.mkdir()
    assert find_job_corpus(tmp_path) == job
    assert list(job.iterdir()) == []
