import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def configurar_graficos(monkeypatch):

    monkeypatch.setattr(plt, "show", lambda: None)

    yield

    plt.close("all")