"""Historical version provenance is independent of the runtime smoke check."""
from check_environment import version_context


def test_reader_and_historical_versions():
    reader = version_context(("3.12.16", "2.12.0", "9.0.3"))
    assert not reader["reference_versions_match"]
    assert "3.12" in reader["reader_runtime"]
    assert "cpu_forward_backward" in reader["version_note"]
    saved = version_context(("3.13.5", "2.10.0", "9.0.2"))
    assert saved["reference_versions_match"]
    assert reader["historical_python_torch_pytest"] == saved["historical_python_torch_pytest"]
