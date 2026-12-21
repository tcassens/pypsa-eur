# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: : 2023-2025 Aleksander Grochowicz & Koen van Greevenbroek
#
# SPDX-License-Identifier: MIT
"""
Solves linear optimal dispatch in hourly resolution using the capacities of
previous capacity expansion in rule `solve_network`.
"""

import json
import logging

import numpy as np
import pandas as pd
import pypsa
import sys
from _helpers import (
    configure_logging,
    set_scenario_config,
    update_config_from_wildcards,
)
from solve_network import prepare_network, collect_kwargs, create_optimization_model
from _benchmark import memory_logger
from mga_helpers import extract_net_load, extract_emissions, extract_objective
from scripts.prepare_sector_network import cluster_heat_buses

logger = logging.getLogger(__name__)


def set_weather(
    n: pypsa.Network,
    n_weather: pypsa.Network,
) -> None:
    """Set weather-dependent parameters from n_weather to n, matched by name.

    In myopic networks, assets of earlier build years (e.g. "DK1 0 solar-2030")
    take the series of the same asset with any build year in n_weather.
    """
    def strip_build_year(names):
        return names.str.replace(r"-\d{4}$", "", regex=True)

    for c, attr in [
        ("Generator", "p_max_pu"),
        ("StorageUnit", "p_max_pu"),
        ("StorageUnit", "inflow"),
        ("Load", "p_set"),
        ("Link", "efficiency"),
        ("Link", "p_max_pu"),  # e.g. BEV charger availability
        ("Store", "e_min_pu"),  # e.g. EV battery DSM
        ("Store", "e_max_pu"),  # e.g. PTES capacity (temperature-dependent)
    ]:
        target = n.pnl(c)[attr]
        source = n_weather.pnl(c)[attr]

        # Check if the source has the same number of snapshots as the target
        if len(target) != len(source):
            logger.error(
                f"Snapshot mismatch between source and target for {c} {attr}: "
                f"{len(source)} != {len(target)}"
            )
            raise ValueError(
                f"Snapshot mismatch between source and target for {c} {attr}: "
                f"{len(source)} != {len(target)}"
            )

        # Exact name first, else the name without build year
        lookup = dict(zip(strip_build_year(source.columns), source.columns))
        lookup.update(zip(source.columns, source.columns))
        matched = {
            col: lookup.get(col, lookup.get(base))
            for col, base in zip(target.columns, strip_build_year(target.columns))
            if col in lookup or base in lookup
        }
        missing = target.columns.difference(list(matched))
        if not missing.empty:
            logger.warning(
                f"{len(missing)} {c} {attr} series not in weather network, kept from design year: "
                f"{list(missing[:5])}"
            )
        target.loc[:, list(matched)] = source[list(matched.values())].values

def apply_shock(n: pypsa.Network, shock: dict) -> None:
    """Scale fuel prices (type price: generator marginal_cost) or demand (type demand: load p_set)
    of the given carriers by factor (run.stress_tests.shocks)."""
    component, attr = {"price": ("Generator", "marginal_cost"), "demand": ("Load", "p_set")}[shock["type"]]
    df = n.df(component)
    selected = df.index[df.carrier.isin(shock["carriers"])]
    if selected.empty:
        raise ValueError(f"No {component} with carriers {shock['carriers']}")
    df.loc[selected, attr] *= shock["factor"]
    pnl = n.pnl(component)[attr]
    pnl_selected = pnl.columns.intersection(selected)
    pnl[pnl_selected] *= shock["factor"]
    logger.info(
        f"Shock {shock['type']}: {attr} x {shock['factor']} for {len(selected)} {component}s "
        f"({len(pnl_selected)} time-varying): {list(selected)}"
    )


def set_co2_price(
    n: pypsa.Network,
    co2_price: float | None = None,
) -> None:
    """Sets CO2 price based on the dual variable of the CO2 constraint (from the already optimized network n,
    or the given co2_price in EUR/tCO2, e.g. the dual of the cost-opt network). Removes CO2 limit."""
    # Follow implementation roughly by Gotske et al, 2024. (https://github.com/ebbekyhl/multi-weather-year-assessment/blob/8aed88728e7a0848de5fd987ff8303761a8f5687/scripts/update_network.py#L150)

    # Extract CO2 price from optimised network
    if co2_price is None:
        co2_price = -n.global_constraints.loc["CO2Limit","mu"] # in EUR/tCO2
    logger.info(f"CO2 price {co2_price:.2f} EUR/t")

    # Remove hard CO2 cap.
    n.remove("GlobalConstraint", "CO2Limit")

    # Add CO2 price to all emitters - note that net removers will have marginal prices lowered by CO2 price.
    # All is weighted by efficiency.
    # bus1: Process emissions, HVC
    process_i = n.links.query('bus1 == "co2 atmosphere"').index
    process = n.links.loc[process_i]
    process_co2_price = co2_price * process.efficiency
    # bus2: power plants, industry, boilers, but also DAC, biomass to liquid etc.
    emitters_i = n.links.query('bus2 == "co2 atmosphere"').index
    emitters = n.links.loc[emitters_i]
    emitters_co2_price = co2_price * emitters.efficiency2 # note that also negative values for net removers are allowed here
    # bus3: chp
    chp_i = n.links.query('bus3 == "co2 atmosphere"').index
    chp = n.links.loc[chp_i]
    chp_co2_price = co2_price * chp.efficiency3

    # Update marginal costs
    n.links.loc[process_i, "marginal_cost"] += process_co2_price
    n.links.loc[emitters_i, "marginal_cost"] += emitters_co2_price
    n.links.loc[chp_i, "marginal_cost"] += chp_co2_price


def extract_shedding_metrics(n: pypsa.Network) -> tuple:
    """
    Extract load and heat shedding time series from solved network.

    Returns
    -------
    load_shedding : pd.DataFrame
        Load shedding time series (excluding battery and H2)
    heat_shedding : pd.DataFrame
        Heat shedding time series
    """
    # Load shedding
    load_shedding = n.generators_t.p.filter(like="load shedding", axis="columns")
    load_shedding = load_shedding.loc[
        :, ~load_shedding.columns.str.contains("battery|H2")
    ].round(0)

    # Heat shedding
    heat_shedding = n.generators_t.p.filter(like="heat shedding", axis="columns")

    return load_shedding, heat_shedding


def extract_marginal_prices(n):
    """
    Extract nodal marginal prices from a solved validation dispatch.

    Returns prices for electricity, H2, CO2, and heat variants.
    Prices are shadow prices of the node balance constraint (EUR/MWh or EUR/t for CO2).

    Returns
    -------
    dict
        Keys: 'electricity', 'h2', 'co2_stored', 'heat_urban_central',
              'heat_urban_decentral', 'heat_rural'.
        Each value is a DataFrame of marginal prices (snapshots x nodes).
    """
    prices = {}

    # Carrier-based buses
    carriers = {
        'electricity': 'AC',
        'h2': 'H2',
        'co2_stored': 'co2 stored',
    }

    for key, carrier in carriers.items():
        buses = n.buses[n.buses.carrier == carrier].index
        if not buses.empty:
            prices[key] = n.buses_t.marginal_price[buses].sort_index(axis=1)
        else:
            logger.warning(f"No buses found for '{key}'")

    # Heat buses (by name pattern)
    heat_patterns = {
        'heat_urban_central': 'urban central heat',
        'heat_urban_decentral': 'urban decentral heat',
        'heat_rural': 'rural heat',
    }

    for key, pattern in heat_patterns.items():
        buses = n.buses[n.buses.index.str.contains(pattern, case=False, na=False)].index
        if not buses.empty:
            prices[key] = n.buses_t.marginal_price[buses].sort_index(axis=1)
        else:
            logger.warning(f"No buses found for '{key}'")

    return prices

if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "test_operations",
            configfiles="config/test_sec.yaml",
            opts="50seg-lv1.0",
            clusters="50",
            sector_opts="Co2L0.0+T+H+B+I+A",
            planning_horizons="2050",
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    solve_opts = snakemake.params.solving["options"]

    # Activate load shedding
    solve_opts["load_shedding"] = True

    np.random.seed(solve_opts.get("seed", 123))

    n = pypsa.Network(snakemake.input.network)
    shock = snakemake.params.get("shock")  # test_shock: design weather, no weather network
    m = pypsa.Network(snakemake.input.weather_network) if shock is None else None

    planning_horizons = snakemake.wildcards.get("planning_horizons", "")

    # Add small buffer to optimal capacities to avoid numerical infeasibilities
    # when running under a different weather year. Scales with retry attempt.
    capacity_buffers = [0.001, 0.005, 0.01, 0.02]
    attempt = snakemake.resources.attempt
    buffer = capacity_buffers[min(attempt - 1, len(capacity_buffers) - 1)]
    logger.info(f"Adding {buffer*100:.2f}% capacity buffer (attempt {attempt})")
    for comp in [n.generators, n.links, n.stores, n.storage_units]:
        for attr in ["p_nom_opt", "e_nom_opt"]:
            if attr in comp.columns:
                comp[attr] *= (1 + buffer)

    try:
        # In the first myopic horizon heat buses are only clustered in add_existing_baseyear
        if shock is None:
            if m.buses.index.str.contains("residential |services ").any():
                cluster_heat_buses(m)
            set_weather(n, m)
        n.optimize.fix_optimal_capacities()
        if shock is not None:
            apply_shock(n, shock)
        # ICE fleet links have no capex, so the design solve sized them to the design-year
        # peak only; keep them extendable so another weather year's transport demand is served.
        ice = n.links.index[(n.links.carrier == "land transport oil") & n.links.capital_cost.eq(0)]
        n.links.loc[ice, "p_nom_extendable"] = True
        logger.info(f"Kept {len(ice)} zero-capex land transport oil links extendable")
        prepare_network(
            n,
            solve_opts=solve_opts,
            foresight=snakemake.params.foresight,
            planning_horizons=planning_horizons,
            co2_sequestration_potential=snakemake.params["co2_sequestration_potential"],
            limit_max_growth=snakemake.params.get("sector", {}).get("limit_max_growth"),
        )
        logging_frequency = snakemake.config.get("solving", {}).get(
            "mem_logging_frequency", 30
        )
        stress_tests = snakemake.config["run"]["stress_tests"]
        if stress_tests.get("mode", "") == "co2-price":
            print("Setting CO2 price based on previous optimization.")
            # own: dual of this network; cost-opt: dual of the cost-opt network of the same horizon
            co2_price_from = stress_tests.get("co2_price_from", "own")
            if co2_price_from == "cost-opt":
                co2_price = -pypsa.Network(snakemake.input.co2_price_network).global_constraints.at["CO2Limit", "mu"]
            elif co2_price_from == "own":
                co2_price = None
            else:
                raise ValueError(f"run.stress_tests.co2_price_from must be 'own' or 'cost-opt', not {co2_price_from!r}")
            logger.info(f"CO2 price from: {co2_price_from}")
            set_co2_price(n, co2_price)
        with memory_logger(
            filename=getattr(snakemake.log, "memory", None), interval=logging_frequency
        ) as mem:
            # On Snakemake retries switch to the retry solver profile (as compute_near_opt_batch)
            solving = snakemake.params.solving
            if attempt > 1:
                solving["solver"]["options"] = solving["solver"].get("retry_options", solving["solver"]["options"])
            logger.info(f"Solver options: {solving['solver']['options']} (attempt {attempt})")
            model_kwargs, solve_kwargs = collect_kwargs(
                snakemake.config,
                snakemake.params.solving,
                planning_horizons,
                log_fn=snakemake.log.solver,
                mode="single",
            )
            create_optimization_model(
                n,
                config=snakemake.config,
                params=snakemake.params,
                model_kwargs=model_kwargs,
                solve_kwargs=solve_kwargs,
                planning_horizons=planning_horizons,
            )
            status, condition = n.optimize.solve_model(**solve_kwargs)
            if status == "warning":
                # fail fast (no IIS on the full model) so Snakemake retries with buffer + retry_options
                raise RuntimeError(f"Solver status: {status}, condition: {condition} (attempt {attempt})")

        logger.info(f"Maximum memory usage: {mem.mem_usage}")

        n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
        n.export_to_netcdf(snakemake.output.network)

        # Extract shedding metrics
        load_shedding, heat_shedding = extract_shedding_metrics(n)

        # Export the results
        load_shedding.round(3).to_csv(snakemake.output.load_shedding)
        heat_shedding.round(3).to_csv(snakemake.output.heat_shedding)

        # Extract net load
        nl = extract_net_load(n, heating=True)
        netload_df = pd.DataFrame({"elec": nl["elec"], "heat": nl["heat"]})
        netload_df.to_csv(snakemake.output.net_load)

        # Extract emissions
        emissions = extract_emissions(n)
        emissions.to_frame(name="co2_flow").to_csv(snakemake.output.emissions)

        # Extract prices
        prices = extract_marginal_prices(n)
        prices["electricity"].to_csv(snakemake.output.elec_prices)
        prices["h2"].to_csv(snakemake.output.h2_prices)
        prices["co2_stored"].to_csv(snakemake.output.co2_prices)

        # Combine and save all heat types
        heat_prices = pd.concat([prices[k] for k in prices if k.startswith('heat_')], axis=1)
        heat_prices.to_csv(snakemake.output.heat_prices)

        # Extract objective value
        obj = extract_objective(n)
        with open(snakemake.output.objective, "w") as f:
            json.dump(obj, f, indent=2)

        with open(snakemake.output.metadata, "w") as f:
            json.dump({"attempt": attempt, "buffer": buffer, "status": status, "condition": condition}, f, indent=2)

    except Exception as e:
        logger.exception(f"Error in test_operations: {e}")
        sys.exit(1)
