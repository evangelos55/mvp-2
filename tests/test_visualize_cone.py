import numpy as np
from visualize.visualize_cone import plot_geometric_cone


def test_plot_geometric_cone_basic():
    """
    Basic smoke test for the geometric cone visualization.
    Ensures the function runs without errors and returns a valid figure/axes.
    """

    # Synthetic test data
    N = 10
    Dp = np.linspace(0.5, 2.0, N)
    Ricci = np.linspace(-1, 1, N)
    labels = [f"PC{i+1}" for i in range(N)]

    # Run the visualization
    fig, ax = plot_geometric_cone(
        Dp=Dp,
        Ricci=Ricci,
        pc_labels=labels,
        title="Test Cone"
    )

    # Assertions
    assert fig is not None, "Figure should not be None"
    assert ax is not None, "Axes should not be None"

    # Check that the axes contain artists (points, circle, etc.)
    assert len(ax.collections) > 0, "Scatter plot should be present"
    assert len(ax.patches) > 0, "Wall circle should be present"

    # Check that the title is correctly set
    assert ax.get_title() == "Test Cone", "Title mismatch"
