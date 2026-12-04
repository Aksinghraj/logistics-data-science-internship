"""
Week 4: supply chain network optimization (mixed-integer linear programming).
Scenario: HYPOTHETICAL weekly distribution network in Rajasthan.
City positions are approximate; demand, capacity and cost figures are assumptions.
Solver  : scipy.optimize.milp (HiGHS)
Run     : python 5_optimize_network.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

# ---------- 1. Scenario data ----------
COORD = {  # approximate latitude, longitude
    "Bhiwadi": (28.21, 76.86), "Bhilwara": (25.35, 74.64), "Jaipur": (26.91, 75.79),
    "Ajmer": (26.45, 74.64), "Jodhpur": (26.24, 73.02), "Kota": (25.18, 75.85),
    "Bikaner": (28.02, 73.31), "Udaipur": (24.58, 73.71), "Alwar": (27.55, 76.63),
    "Sikar": (27.61, 75.14), "Pali": (25.77, 73.32), "Sri Ganganagar": (29.90, 73.88),
    "Bharatpur": (27.22, 77.49)}
PLANTS = {"Bhiwadi": 1300, "Bhilwara": 1000}                       # pallets per week
DCS = {  # candidate warehouse: (capacity pallets/week, fixed cost INR/week)
    "Jaipur": (1100, 450000), "Ajmer": (800, 260000), "Jodhpur": (800, 290000),
    "Kota": (700, 250000), "Bikaner": (600, 210000), "Udaipur": (600, 240000)}
DEMAND = {"Jaipur": 420, "Alwar": 130, "Sikar": 110, "Ajmer": 140, "Jodhpur": 240,
          "Pali": 70, "Bikaner": 120, "Sri Ganganagar": 90, "Kota": 190,
          "Bharatpur": 90, "Udaipur": 170, "Bhilwara": 100}
P = dict(road_factor=1.3, speed_kmh=40, handling_hours=2, inbound_rate=4.0, outbound_rate=7.0,
         handling_cost=40, max_hours=12, unmet_penalty=20000)
# rates are INR per pallet-km; max_hours covers handling plus last-mile driving

def road_km(a, b):
    """Great-circle distance multiplied by a road factor (an estimate, not a map route)."""
    (la1, lo1), (la2, lo2) = np.radians(COORD[a]), np.radians(COORD[b])
    h = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 2 * 6371 * np.arcsin(np.sqrt(h)) * P_now["road_factor"]
P_now = P

# ---------- 2. Model ----------
def solve(demand_factor=1.0, transport_factor=1.0, max_hours=None, closed=(),
          force_open=None, single_source=False):
    """
    Decision variables
      x[p,w]  pallets from plant p to warehouse w      (continuous)
      z[w,c]  pallets from warehouse w to customer c   (continuous)
      y[w]    1 if warehouse w is open                 (binary)
      u[c]    unmet demand of customer c               (continuous, heavily penalised)
      a[w,c]  1 if w is the only supplier of c         (binary, single sourcing only)
    """
    limit = P["max_hours"] if max_hours is None else max_hours
    plants, dcs, custs = list(PLANTS), list(DCS), list(DEMAND)
    dem = {c: DEMAND[c] * demand_factor for c in custs}
    names = ([("x", p, w) for p in plants for w in dcs] + [("z", w, c) for w in dcs for c in custs]
             + [("y", w) for w in dcs] + [("u", c) for c in custs])
    if single_source:
        names += [("a", w, c) for w in dcs for c in custs]
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    cost, lower, upper, integer = np.zeros(n), np.zeros(n), np.full(n, np.inf), np.zeros(n)

    hours = {(w, c): P["handling_hours"] + road_km(w, c) / P["speed_kmh"] for w in dcs for c in custs}
    for p in plants:
        for w in dcs:
            cost[idx["x", p, w]] = road_km(p, w) * P["inbound_rate"] * transport_factor
    for w in dcs:
        cost[idx["y", w]] = DCS[w][1]
        integer[idx["y", w]] = 1
        upper[idx["y", w]] = 0 if w in closed else 1
        if force_open is not None:
            lower[idx["y", w]] = upper[idx["y", w]] = int(w in force_open)
        for c in custs:
            cost[idx["z", w, c]] = road_km(w, c) * P["outbound_rate"] * transport_factor + P["handling_cost"]
            if hours[w, c] > limit:                        # service-time constraint
                upper[idx["z", w, c]] = 0
            if single_source:
                integer[idx["a", w, c]] = 1; upper[idx["a", w, c]] = 1
    for c in custs:
        cost[idx["u", c]] = P["unmet_penalty"]

    rows = []                                              # (coefficients, lower, upper)
    for c in custs:                                        # demand: supplied + unmet = demand
        rows.append(({**{idx["z", w, c]: 1 for w in dcs}, idx["u", c]: 1}, dem[c], dem[c]))
    for p in plants:                                       # plant capacity
        rows.append(({idx["x", p, w]: 1 for w in dcs}, -np.inf, PLANTS[p]))
    for w in dcs:                                          # flow balance and warehouse capacity
        rows.append(({**{idx["x", p, w]: 1 for p in plants},
                      **{idx["z", w, c]: -1 for c in custs}}, 0, 0))
        rows.append(({**{idx["z", w, c]: 1 for c in custs}, idx["y", w]: -DCS[w][0]}, -np.inf, 0))
        for c in custs:                                    # ship only from open warehouses (tightens model)
            rows.append(({idx["z", w, c]: 1, idx["y", w]: -min(dem[c], DCS[w][0])}, -np.inf, 0))
            if single_source:
                rows.append(({idx["z", w, c]: 1, idx["a", w, c]: -dem[c]}, -np.inf, 0))
    if single_source:
        for c in custs:
            rows.append(({idx["a", w, c]: 1 for w in dcs}, -np.inf, 1))

    A = lil_matrix((len(rows), n))
    for r, (coef, _, _) in enumerate(rows):
        for j, v in coef.items():
            A[r, j] = v
    lb, ub = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    res = milp(cost, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integer,
               bounds=Bounds(lower, upper), options={"mip_rel_gap": 1e-6, "time_limit": 120})
    assert res.status == 0, f"Solver did not reach an optimal solution: {res.message}"

    # ---------- independent verification ----------
    v = res.x
    activity = A.tocsr() @ v
    assert (activity >= lb - 1e-5).all() and (activity <= ub + 1e-5).all(), "Constraint violated"
    assert (v >= lower - 1e-6).all() and (v <= upper + 1e-6).all(), "Bound violated"

    flows = pd.DataFrame([(w, c, v[idx["z", w, c]], road_km(w, c), hours[w, c])
                          for w in dcs for c in custs if v[idx["z", w, c]] > 1e-6],
                         columns=["Warehouse", "Customer", "Pallets", "Km", "Hours"])
    inbound = pd.DataFrame([(p, w, v[idx["x", p, w]], road_km(p, w)) for p in plants for w in dcs
                            if v[idx["x", p, w]] > 1e-6], columns=["Plant", "Warehouse", "Pallets", "Km"])
    open_dcs = [w for w in dcs if v[idx["y", w]] > .5]
    parts = {
        "Fixed": sum(DCS[w][1] for w in open_dcs),
        "Inbound": (inbound.Pallets * inbound.Km).sum() * P["inbound_rate"] * transport_factor,
        "Outbound": (flows.Pallets * flows.Km).sum() * P["outbound_rate"] * transport_factor,
        "Handling": flows.Pallets.sum() * P["handling_cost"]}
    unmet = sum(v[idx["u", c]] for c in custs)
    served = flows.Pallets.sum()
    assert abs(sum(parts.values()) + unmet * P["unmet_penalty"] - res.fun) < 1, "Cost check failed"
    summary = {**parts, "Operating_cost": sum(parts.values()), "Unmet": unmet,
               "Cost_per_pallet": sum(parts.values()) / served,
               "Avg_hours": (flows.Pallets * flows.Hours).sum() / served,
               "Max_hours": flows.Hours.max(), "Open": ", ".join(open_dcs)}
    return summary, flows, inbound

# ---------- 3. Scenarios ----------
SCENARIOS = {
    "Optimized base case": {},
    "All six warehouses open": {"force_open": list(DCS)},
    "Single sourcing": {"single_source": True},
    "Delivery limit 8 hours": {"max_hours": 8},
    "Delivery limit 16 hours": {"max_hours": 16},
    "Demand +20%": {"demand_factor": 1.2},
    "Transport cost +25%": {"transport_factor": 1.25},
    "Jaipur warehouse closed": {"closed": ("Jaipur",)}}
results, solutions = {}, {}
for name, args in SCENARIOS.items():
    results[name], flows, inbound = solve(**args)
    solutions[name] = (flows, inbound)
table = pd.DataFrame(results).T
base = results["Optimized base case"]

# Cost against service time trade-off
frontier = pd.DataFrame([{"Limit_hours": h, **solve(max_hours=h)[0]} for h in [7, 8, 9, 10, 11, 12, 14, 16, 18]])
# Sensitivity of the warehouse choice to assumed fixed costs and rates
sens = []
original = dict(DCS)
for factor in [.5, .75, 1, 1.25, 1.5]:
    for w, (cap, fixed) in original.items():
        DCS[w] = (cap, fixed * factor)
    s = solve()[0]
    sens.append({"Fixed_cost_factor": factor, "Open": s["Open"], "Operating_cost": s["Operating_cost"]})
DCS.update(original)
sens = pd.DataFrame(sens)

# ---------- 4. Charts ----------
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#999999"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(name, dpi=170); plt.close(fig)

def network_map(name, filename):
    flows, inbound = solutions[name]
    fig, ax = plt.subplots(figsize=(8, 6.6))
    for _, r in inbound.iterrows():
        (a, b), (c, d) = COORD[r.Plant], COORD[r.Warehouse]
        ax.plot([b, d], [a, c], color=ORANGE, linestyle="--", linewidth=.6 + r.Pallets / 300)
    for _, r in flows.iterrows():
        (a, b), (c, d) = COORD[r.Warehouse], COORD[r.Customer]
        ax.plot([b, d], [a, c], color=BLUE, linewidth=.6 + r.Pallets / 150, alpha=.8)
    opened = set(results[name]["Open"].split(", "))
    for city, (lat, lon) in COORD.items():
        ax.scatter(lon, lat, s=18, color=GREY, zorder=3)
        if city in DCS:
            ax.scatter(lon, lat, s=110, marker="s", color=BLUE if city in opened else "white", edgecolor="black", zorder=4)
        if city in PLANTS:
            ax.scatter(lon, lat, s=150, marker="^", color=ORANGE, edgecolor="black", zorder=5)
        ax.annotate(city, (lon, lat), xytext=(5, 6), textcoords="offset points", fontsize=8.5)
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=c, markeredgecolor="black", markersize=9, label=l)
               for m, c, l in [("^", ORANGE, "Plant"), ("s", BLUE, "Open warehouse"), ("s", "white", "Closed candidate"), ("o", GREY, "Customer city")]]
    handles += [plt.Line2D([], [], color=ORANGE, linestyle="--", label="Inbound"), plt.Line2D([], [], color=BLUE, label="Delivery")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    ax.set(title=f"{name} (schematic, line width shows volume)", xlabel="Longitude", ylabel="Latitude")
    ax.set_aspect(1.12); save(fig, filename)

network_map("Optimized base case", "opt_1_base_network.png")
network_map("Jaipur warehouse closed", "opt_2_disruption_network.png")

fig, ax = plt.subplots(figsize=(9, 4.8))
order = list(SCENARIOS)[::-1]
left = np.zeros(len(order))
for part, color, hatch in [("Fixed", BLUE, ""), ("Inbound", ORANGE, "//"), ("Outbound", GREEN, ""), ("Handling", GREY, "..")]:
    values = table.loc[order, part].astype(float).values / 1e5
    ax.barh(order, values, left=left, color=color, hatch=hatch, edgecolor="white", label=part); left += values
for i, (v, u) in enumerate(zip(left, table.loc[order, "Unmet"])):
    ax.text(v + .2, i, f"{v:.2f}" + (f" ({u:.0f} unmet)" if u > .5 else ""), va="center", fontsize=8.5)
ax.set(title="Weekly operating cost by scenario", xlabel="INR lakh per week", xlim=(0, left.max() * 1.22))
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.4, -.14)); save(fig, "opt_3_scenario_cost.png")

fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
axes[0].plot(frontier.Limit_hours, frontier.Operating_cost / 1e5, marker="o", color=BLUE)
axes[0].set(title="Cost and service trade-off", ylabel="Cost (INR lakh)")
axes[1].plot(frontier.Limit_hours, frontier.Unmet, marker="s", color=ORANGE)
axes[1].set(ylabel="Unmet pallets", xlabel="Maximum delivery time allowed (hours)")
save(fig, "opt_4_tradeoff.png")

flows, _ = solutions["Optimized base case"]
used = flows.groupby("Warehouse").Pallets.sum()
util = pd.Series({w: used[w] / DCS[w][0] * 100 for w in used.index}).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.barh(util.index, util.values, color=BLUE)
for i, (w, v) in enumerate(util.items()): ax.text(v + 1, i, f"{v:.0f}% ({used[w]:.0f}/{DCS[w][0]})", va="center", fontsize=9)
ax.set(title="Warehouse capacity used (base case)", xlabel="Percent", xlim=(0, 130)); save(fig, "opt_5_utilisation.png")

# ---------- 5. Export ----------
with pd.ExcelWriter("optimization_results.xlsx") as xl:
    table.to_excel(xl, sheet_name="Scenarios")
    solutions["Optimized base case"][0].round(2).to_excel(xl, sheet_name="Base_Deliveries", index=False)
    solutions["Optimized base case"][1].round(2).to_excel(xl, sheet_name="Base_Inbound", index=False)
    frontier.to_excel(xl, sheet_name="Service_Tradeoff", index=False)
    sens.to_excel(xl, sheet_name="Fixed_Cost_Sensitivity", index=False)
    for name, (f, i) in solutions.items():
        if name != "Optimized base case":
            f.round(2).to_excel(xl, sheet_name=name[:31].replace("%", "pct"), index=False)
pd.set_option("display.width", 250)
text = "\n".join([
    f"Total base demand: {sum(DEMAND.values())}  Plant capacity: {sum(PLANTS.values())}",
    "\nSCENARIOS\n" + table.to_string(), "\nBASE DELIVERIES\n" + solutions['Optimized base case'][0].round(1).to_string(index=False),
    "\nBASE INBOUND\n" + solutions['Optimized base case'][1].round(1).to_string(index=False),
    "\nCLOSED JAIPUR DELIVERIES\n" + solutions['Jaipur warehouse closed'][0].round(1).to_string(index=False),
    "\nTRADE-OFF\n" + frontier.to_string(index=False), "\nSENSITIVITY\n" + sens.to_string(index=False)])
print(text); open("optimization_results.txt", "w").write(text)
