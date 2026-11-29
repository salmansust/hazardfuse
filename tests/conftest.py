import pytest

from hazardfuse.synthetic import make_site_arrays


@pytest.fixture
def arrays():
    return make_site_arrays()
