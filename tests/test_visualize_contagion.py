import numpy as np
from visualize.visualize_contagion import plot_contagion_graph


def test_plot_contagion_graph_basic():
    """
    Basic smoke test for the contagion graph visualization.
    Ensures the function runs without errors and returns a valid figure/axes.
    """

    # Synthetic test data
    N = 8
    np.random.seed(42)

    # Random contagion matrix with zero diagonal
    C = np.abs(np.random.randn(N, N))
    np.fill_diagonal(C, 0)

    # Twist values
    twist = np.linspace(-1, 1, N)

    # Labels
    labels = [f"PC{i+1}" for i in range(N)]

    # Run the visualization
    fig, ax = plot_contagion_graph(
        contagion_matrix=C,
        twist_values=twist,
        pc_labels=labels,
        title="Test Contagion Graph"
    )

    # Assertions
    assert fig is not None, "Figure should not be None"
    assert ax is not None, "Axes should not be None"

    # Check that nodes were drawn (NetworkX draws nodes as PathCollections)
    assert len(ax.collections) > 0, "Node collection should be present"

    # Check that edges were drawn (LineCollection or FancyArrowPatch)
    assert len(ax.patches) > 0, "Edges or arrows should be present"

    # Check title
    assert ax.get_title() == "Test Contagion Graph", "Title mismatch"
