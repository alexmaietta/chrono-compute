# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute as cc


def test_exposes_the_build_version_as_the_package_version() -> None:
    build_info = cc.get_build_info()

    assert cc.__version__ == build_info.full_version
    assert build_info.full_version.startswith(str(build_info.version))


def test_records_a_commit_and_a_build_date() -> None:
    build_info = cc.get_build_info()

    assert build_info.commit
    assert build_info.build_date
