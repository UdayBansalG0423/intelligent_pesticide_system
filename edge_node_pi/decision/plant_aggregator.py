def aggregate_plant_severity(infected_ratios):
    """
    infected_ratios: list of infected area ratios per leaf
    """
    if not infected_ratios:
        return 0.0, 0

    avg_ratio = sum(infected_ratios) / len(infected_ratios)

    if avg_ratio < 0.05:
        level = 0
    elif avg_ratio < 0.25:
        level = 1
    elif avg_ratio < 0.50:
        level = 2
    else:
        level = 3

    return avg_ratio, level
