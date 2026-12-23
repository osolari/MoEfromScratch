"""Small console helpers. No changes to tensors, global settings or saved values."""


def sci(value, places=3):
    """Render floating-point entries only, preserving IDs, counts and axes."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float):
        return f"{value:.{places}e}"
    if isinstance(value, (list, tuple)):
        left, right = ("[", "]") if isinstance(value, list) else ("(", ")")
        fields = ", ".join(sci(entry, places) for entry in value)
        return left + fields + right
    return str(value)


def show_row(label, row, places=3):
    """Keep four coordinates per line with explicit, zero-based feature slices."""
    values = row.tolist() if hasattr(row, "tolist") else row
    for lo in range(0, len(values), 4):
        hi = min(lo + 4, len(values))
        print(f"{label} [{lo}:{hi}]  {sci(values[lo:hi], places)}")
