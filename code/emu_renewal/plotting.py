from typing import List, Dict, Optional, Tuple
from pathlib import Path
import warnings
import yaml as yml
import numpy as np
from random import choice
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde, spearmanr
from plotly import graph_objects as go
from plotly.subplots import make_subplots
import arviz as az
from numpyro import distributions as dist
from matplotlib import pyplot as plt
from matplotlib.pyplot import subplots
from matplotlib.cm import ScalarMappable
from matplotlib.pyplot import get_cmap
from matplotlib.colors import Normalize
import matplotlib.dates as mdates
import pycountry_convert as pc
from geopandas import GeoDataFrame
from IPython.display import display, Markdown
from plotly import graph_objects as go
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Rectangle

from emu_renewal.calibration import StandardCalib
from emu_renewal.constants import (
    ANALYSIS_TYPES,
    ANALYSIS_NAMES,
    SOURCE_ABBREVS,
    SOURCE_COLOURS,
    FB_ANALYSIS_TYPES,
    OXCGRT_ANALYSIS_TYPES,
    MOB_LOCATION_SOURCE_MAP,
    DUR_MIN,
    DUR_REL_MAX,
    TARGET_TYPES,
    VAR_NAME_MAP,
    INCLUSION_COLOURS,
    LOCATION_NAME_MAP,
    G_MOB_LOCATION_CMAP,
    MOB_LOCATION_ABBREVS,
    SHORT_COUNTRY_NAMES,
    OXCGRT_COLMAP,
    OXCGRT_LOCS,
    CONT_CMAP,
)
from emu_renewal.inputs import (
    DATA_PATH,
    get_requested_scaler,
    get_gdps,
    get_country_pop,
    get_world_shp,
    get_weight_posts,
    get_g_mob_quants,
    get_cgrt_quants,
    get_indep_cgrt_quants,
    get_smoothed_trunc_scale_ts,
    get_oxcgrt_data,
    find_oxcgrt_country_data,
    get_rel_oxcgrt_cols,
    scale_oxcgrt_pols,
    get_oxcgrt,
    get_oxcgrt_weight_cols,
)
from emu_renewal.outputs import (
    get_idatas_for_analysis_type,
    get_median_ratios,
    get_param_vals_by_analysis,
)
from emu_renewal.utils import (
    get_param_dim,
    get_beta_params_from_mean_var,
    get_country_short_name,
    get_country_name,
    get_countries_by_continent,
    get_cont_of_country,
    to_iso3,
    iso3_to_iso2,
    wb_iso3,
)

MOB_SOURCE_COLOURS = SOURCE_COLOURS
MOB_SOURCE_ABBREVS = SOURCE_ABBREVS

plt.style.use("ggplot")
MM = 1.0 / 25.4
# light_palette = sns.husl_palette(len(OXCGRT_COLMAP["custom"]), s=0.55, l=0.72).as_hex()
light_palette = sns.color_palette("colorblind", len(OXCGRT_COLMAP["custom"])).as_hex()
OXCGRT_LOCATION_CMAP = dict(zip(OXCGRT_COLMAP["custom"], light_palette))

# line_palette = sns.husl_palette(len(OXCGRT_COLMAP["custom"]), s=1.0, l=0.35).as_hex()
line_palette = sns.color_palette("colorblind", len(OXCGRT_COLMAP["custom"])).as_hex()
OXCGRT_LOCATION_LINE_CMAP = dict(zip(OXCGRT_COLMAP["custom"], line_palette))


def get_standard_subplot(
    n_subplots: int,
    n_cols: int,
) -> tuple:
    """Get a standard multi-panel figure, axes combination
    that works well with previewing in Quarto.

    Args:
        n_subplots: Total number of panels
        n_cols: Number of columns

    Returns:
        The figure and the axes
    """
    n_rows = int(np.ceil(n_subplots / n_cols))
    height = min([1.0 + n_rows * 2.8, 13])  # Ceiling stops Quarto adding blank pages
    return plt.subplots(n_rows, n_cols, figsize=[12, height])


def plot_analysis_fit(
    spaghetti: pd.DataFrame,
    targets: Dict[str, pd.Series],
    out_req: List[str],
) -> go.Figure:
    """Plot model outputs and compare against targets where available.

    Args:
        spaghetti: Output of run_for_spaghetti
        targets: Calibration targets
        out_req: Names of the outputs for plotting

    Returns:
        The figure
    """
    fig = make_subplots(
        rows=len(out_req),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        horizontal_spacing=0.05,
        subplot_titles=out_req,
    ).update_layout(height=300 * len(out_req), width=800, showlegend=False)
    out_style = {"color": "black", "width": 0.5}
    targ_style = {"color": "red"}
    for o, out in enumerate(out_req):
        for col in spaghetti[out].columns:
            line = go.Scatter(x=spaghetti.index, y=spaghetti[out][col], line=out_style)
            fig.add_trace(line, row=o + 1, col=1)
        if out in targets:
            target = targets[out]
            target_scatter = go.Scatter(x=target.index, y=target, mode="markers", line=targ_style)
            fig.add_trace(target_scatter, row=o + 1, col=1)
    return fig


def plot_multianalysis_fit(
    targets: Dict[str, pd.Series],
    spaghs: Dict[str, pd.DataFrame],
) -> plt.Figure:
    """Plot the fit of each of the analyses to data
    using spaghetti and calibration targets.

    Args:
        targets: The calibration targets
        spaghs: The spaghettis

    Returns:
        The figure
    """
    msg = ".*axis already has a converter set*"
    warnings.filterwarnings("ignore", message=msg)
    pd.options.plotting.backend = "matplotlib"
    n_analyses = len(spaghs)
    n_targs = len(targets)
    ordered_analyses = [a for a in ANALYSIS_TYPES if a in spaghs]
    ordered_targets = [t for t in TARGET_TYPES if t in targets]
    fig, axes = plt.subplots(n_targs, n_analyses, figsize=[12, 13], sharey="row")
    for a, analysis in enumerate(ordered_analyses):
        a_spaghs = spaghs[analysis]
        analysis_name = (
            ANALYSIS_NAMES[analysis] if len(ordered_analyses) < 4 else SOURCE_ABBREVS[analysis]
        )
        for o, out in enumerate(ordered_targets):
            ax = axes[o] if n_analyses == 1 else axes[o, a]
            a_spaghs[out].plot(ax=ax, legend=False, color="black", linewidth=0.1, alpha=0.1)
            target = targets[out]
            ax.plot(target.index, target, linewidth=0.0, marker=".")
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=70)
            if o == 0:
                ax.set_title(analysis_name, fontsize=15)
            if a == 0:
                ax.set_ylabel(TARGET_TYPES[out], fontsize=15)
            ymax = ax.get_ylim()[1]
            targ_max = max(targets[out]) * 1.5
            if ymax > targ_max and out != "seropos" and "prop_" not in out:
                ylim = min([ymax, targ_max])
                ax.set_ylim(-ylim * 0.05, ylim)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.05)
    plt.close()
    return fig


def plot_prior_post(
    iso3: str,
    req_vars: List[str],
    priors: List[dist.Distribution],
    idata: az.InferenceData,
) -> plt.figure:
    """Plot comparison of calibration posterior estimates
    for parameters against their prior distributions.

    Args:
        iso3: The country identifier
        req_vars: Names of the parameters to plot
        priors: Prior distributions for the parameters
        idata: Calibration inference data

    Returns:
        The figure
    """
    country = get_country_name(iso3)
    n_rows = int(np.ceil(len(priors) / 2)) + 3
    grid = [n_rows, 3]
    fig = az.plot_density(idata, var_names=req_vars, shade=0.3, grid=grid, figsize=[10, 40])
    for ax in fig.ravel():
        ax_limits = ax.get_xlim()
        param = ax.title.get_text().split("\n")[0]
        if param:
            x_vals = np.linspace(*ax_limits, 50)
            distri = priors[param]
            if len(distri.batch_shape) == 0:
                y_vals = np.exp(distri.log_prob(x_vals))
            else:
                y_vals = np.exp(distri.log_prob(x_vals[:, None])[:, 0])
            y_vals *= ax.get_ylim()[1] / max(y_vals)
            ax.fill_between(x_vals, y_vals, color="k", alpha=0.2, linewidth=2)
    ax.figure.suptitle(country, fontsize=30, y=1.0)
    return ax.figure.tight_layout()


def get_prior_vals_from_dist(
    eval_points: List[float],
    dist: dist.Distribution,
    i_element: int,
) -> np.array:
    """Get the densities of a distribution,
    accounting for it potentially having multiple elements
    (i.e. being multiple distributions).

    Args:
        eval_points: Points at which to evaluate
        dist: The distribution(s)
        i_element: The element of the distribution

    Returns:
        The values
    """
    multi_dist = len(dist.batch_shape) > 0
    logp = dist.log_prob
    log_vals = logp(eval_points[:, None])[:, i_element] if multi_dist else logp(eval_points)
    return np.exp(log_vals)


def get_flat_priors() -> Dict[str, str]:
    """Get the prior information,
    but without the top level of the dictionary,
    so that the names of all the priors are the first dictionary level.

    Returns:
        The flattened prior information
    """
    loaded_priors = yml.safe_load(open(DATA_PATH / "evidence/priors.yml", "r"))
    flat_priors = {}
    for v in loaded_priors.values():
        flat_priors.update(v)
    return flat_priors


def get_param_display_name(
    param: str,
    param_dim: int,
    param_idx: int,
    var_names: List[str],
    prior_info: Dict[str, str],
) -> str:
    """Get parameter name, accounting for parameters
    that are vectors over multiple strains.

    Args:
        param: Parameter name
        param_dim: Number of elements to parameter
        param_idx: Index of this parameter element
        var_names: Names of the modelled variants
        prior_info: Output of get_flat_priors

    Returns:
        The formatted parameter name
    """
    var_idx = param_idx + 1 if param in ["relinfect", "relseverity"] else param_idx
    var_ext = "" if param_dim == 1 else f", {VAR_NAME_MAP[var_names[var_idx]]}"
    return prior_info[param]["short_name"] + var_ext


def plot_prior_multipost(
    var_names: List[str],
    priors: Dict[str, dist.Distribution],
    idatas: Dict[str, az.InferenceData],
    n_cols: int,
    priors_analysis: str,
):
    """Plot comparison of parameter prior distribution
    to posterior from each mobility analysis type.

    Args:
        var_names: Names of the variables to plot
        priors: The prior distributions
        idatas: The calibration results for each analysis type
        n_cols: Number of columns for figure
    """

    # Preparation
    idata = idatas[priors_analysis]
    prior_info = get_flat_priors()
    params = [p for p in prior_info if "proc" not in p and p in idata.posterior]
    n_axes = sum([get_param_dim(p, idata) for p in params]) + 1
    n_rows = int(np.ceil(n_axes / n_cols))
    height = min(2.0 + n_rows * 2.0, 13.0)

    # Plotting
    fig, ax = plt.subplots(n_rows, n_cols, figsize=[12, height])
    axes = ax.ravel()
    n_ax = 0
    for p in params:

        # Posteriors
        analyses = [a for a in ANALYSIS_NAMES if a in idatas]
        for a in analyses:
            idata = idatas[a]
            colour = [SOURCE_COLOURS[a]]
            az.plot_density(idata, ax=axes[n_ax:], hdi_prob=0.99, colors=colour, var_names=p)

            # Legend
            if p == params[-1]:
                ax = axes[n_ax]
                line = ax.get_lines()[-3]
                line.set_label(ANALYSIS_NAMES[a])
                ax.legend()
                handles, labels = ax.get_legend_handles_labels()
                ax.get_legend().remove()

        # Prior
        p_dim = get_param_dim(p, idata)
        for d in range(p_dim):
            ax = axes[n_ax]
            x_vals = np.linspace(*ax.get_xlim(), 100)
            y_vals = get_prior_vals_from_dist(x_vals, priors[p], d)
            ax.fill_between(x_vals, y_vals, color="k", alpha=0.2)
            display_name = get_param_display_name(p, p_dim, d, var_names, prior_info)
            ax.set_title(display_name, fontsize=12)
            plt.setp(ax.xaxis.get_majorticklabels(), fontsize=10)
            n_ax += 1

    # Show legend
    ax = axes[n_ax]
    ax.legend(handles=handles, labels=labels, loc="center")

    # Suppress unused axes
    for a in range(n_ax, len(axes)):
        axes[a].set_axis_off()

    fig.tight_layout()
    plt.close()
    return fig


def plot_imm_props(
    spaghetti: pd.DataFrame,
) -> go.Figure:
    """Plot susceptible population proportions from
    a randomly selected run from calibratin spaghetti.

    Args:
        spaghetti: Spaghetti

    Returns:
        The figure
    """
    imm_groups = sorted(
        [c for c in set(spaghetti.columns.get_level_values(0)) if c.startswith("sus_")]
    )
    run = choice(spaghetti.columns.get_level_values(1))
    return spaghetti.xs(run, axis=1, level=1)[imm_groups].plot.area()


def plot_beta_priors(
    priors: Dict[str, dict],
):
    """Plot the beta-distributed prior distributions

    Args:
        priors: The beta-distributed priors
    """
    fig, axes = plt.subplots(len(priors), 1, figsize=(15, 15))
    for p, (param_name, param) in enumerate(priors.items()):

        # Get the distribution
        a, b = get_beta_params_from_mean_var(param["mean"], param["std"])
        distri = dist.Beta(a, b)

        # Calculate the values
        max_val = 1.0 if param_name in ["cdr", "cross_immunity"] else 0.05
        x_vals = np.linspace(0.0, max_val, 1000)
        y_vals = np.exp(distri.log_prob(x_vals))

        # Plot
        ax = axes[p]
        ax.set_title(param["param_name"], fontsize=24)
        ax.fill_between(x_vals, y_vals, color="0.8")
        ax.plot(x_vals, y_vals, color="k", linewidth=2.0)
        ax.tick_params(axis="both", labelsize=20)
        ax.set_yticks([])

    fig.tight_layout()


def plot_duration_params(
    duration_params: Dict[str, dict],
):
    """Plot the duration parameter priors, including the generation time
    and the various delays used in convolutions.

    Args:
        duration_params: The duration parameters loaded from the priors yaml
    """
    sd_xmax = 15.0
    dur_param_types = [p.rsplit("_", 1)[0] for p in duration_params if p != "gen_mean_oc"]
    dur_types = list(dict.fromkeys(dur_param_types))  # Using set() loses the ordering of this list

    fig, axes = plt.subplots(len(dur_types), 2, figsize=(15, 18), width_ratios=[2, 1])
    for d, dur in enumerate(dur_types):

        # Extract prior values
        mean_str = "immune" if dur == "immune" else dur + "_mean"
        mean_param = duration_params[mean_str]
        mean_mean = mean_param["mean"]
        mean_sd = mean_param["sd"]
        if dur != "immune":
            sd_str = "immune" if dur == "immune" else dur + "_sd"
            sd_param = duration_params[sd_str]
            sd_mean = sd_param["mean"]
            sd_sd = sd_param["sd"]

        # Get the distributions
        mean_prior = dist.TruncatedNormal(
            mean_mean, mean_sd, low=DUR_MIN, high=mean_mean * DUR_REL_MAX
        )
        sd_prior = dist.TruncatedNormal(sd_mean, sd_sd, low=DUR_MIN, high=sd_mean * DUR_REL_MAX)

        # Calculate the values
        mean_xmax = 300.0 if dur == "immune" else 30.0
        mean_x_vals = np.linspace(0.0, mean_xmax, 1000)
        sd_x_vals = np.linspace(0.0, sd_xmax, 1000)
        mean_y_vals = np.exp(mean_prior.log_prob(mean_x_vals))
        sd_y_vals = np.exp(sd_prior.log_prob(sd_x_vals))

        # Plot mean
        mean_ax = axes[d, 0]
        mean_ax.fill_between(mean_x_vals, mean_y_vals, color="0.8")
        mean_ax.plot(mean_x_vals, mean_y_vals, color="k", linewidth=2.0)
        mean_ax.set_title(mean_param["param_name"].replace(" (days)", ""), fontsize=22)
        mean_ax.set_xlabel("days", fontsize=18)
        mean_ax.tick_params(axis="both", labelsize=18)
        mean_ax.set_yticks([])

        # Plot SD
        sd_ax = axes[d, 1]
        if dur != "immune":
            sd_ax.fill_between(sd_x_vals, sd_y_vals, color="0.8")
            sd_ax.plot(sd_x_vals, sd_y_vals, color="k", linewidth=2.0)
            sd_ax.set_title(sd_param["param_name"].replace(" (days)", ""), fontsize=22)
            sd_ax.set_xlabel("days", fontsize=18)
            sd_ax.tick_params(axis="both", labelsize=18)
            sd_ax.set_yticks([])
        else:
            sd_ax.set_axis_off()

    fig.tight_layout()


def plot_proc_comparison(
    procs: Dict[str, pd.DataFrame],
    countries: List[str],
    analysis_paths: Dict[str, Dict[str, Path]],
    req_analyses: List[str],
    n_cols: int = 3,
) -> plt.Figure:
    """Plot the comparison of
    the transmission scaling process
    across analysis types.

    Args:
        procs: Transmission process data
        countries: Names of the countries
        analysis_paths: Paths for the runs
        req_analyses: User request of the analyses to plot
        n_cols: Number of subplot columns

    Returns:
        The figure
    """
    fig, axes = get_standard_subplot(len(countries), n_cols)
    flat_axes = axes.ravel()

    # Plot results by country
    for c, iso3 in enumerate(countries):
        ax = flat_axes[c]
        ax.set_title(get_country_name(iso3))
        analyses = [
            a for a in MOB_SOURCE_COLOURS if a in analysis_paths[iso3] and a in req_analyses
        ]
        for a in analyses:
            quants = procs[iso3][a].quantile([0.025, 0.5, 0.975], axis=1).T
            colour = MOB_SOURCE_COLOURS[a]
            label = MOB_SOURCE_ABBREVS[a]
            ax.plot(quants.index, quants[0.5], color=colour, label=label, linewidth=2.0)
            ax.fill_between(quants.index, quants[0.025], quants[0.975], alpha=0.1, color=colour)
        if c == 0:
            ax.legend()
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=70)

    # Switch off unused axes
    for ax in flat_axes[c + 1 :]:
        ax.set_axis_off()

    fig.tight_layout()
    plt.close()
    return fig


def plot_kde_comparison(
    data: Dict[str, pd.DataFrame],
    legend_always_on: bool,
) -> plt.figure:
    """Plot the comparison of the kernel density of some
    repeatedly sampled quantity (posterior or parameter)
    for each analysis type by country.

    Args:
        data: The values of interest for each country
        legend_always_on: Whether to always keep the legend on

    Returns:
        The figure
    """
    fig, axes = get_standard_subplot(len(data), 4)
    flat_axes = axes.ravel()

    # Plot the density distribtion by country
    for c, (iso3, likes) in enumerate(data.items()):
        likes = likes.rename(columns=MOB_SOURCE_ABBREVS)
        ax = flat_axes[c]
        ax.set_title(get_country_name(iso3))
        colours = [MOB_SOURCE_COLOURS[a] for a in data[iso3].columns]
        legend = True if c == 0 or legend_always_on else False
        sns.kdeplot(
            likes, 
            fill=True, 
            ax=ax, 
            palette=colours, 
            alpha=0.1, 
            linewidth=1.5, 
            common_norm=False, 
            legend=legend,
        )
        ax.vlines(likes.median(), 0, 0.1, colors=colours, transform=ax.get_xaxis_transform())
        ax.set_xlim(0, likes.quantile(0.999).max())        
        ax.set_yticks([])
        ax.set_ylabel("")

    # Switch off unused axes
    for ax in flat_axes[c + 1 :]:
        ax.set_axis_off()

    fig.tight_layout()
    plt.close()
    return fig


def plot_weights_by_country(
    job_path: Path,
    countries: List[str],
    analysis_type: str,
) -> plt.figure:
    """Plot the mobility weight posteriors for each
    of the domains implemented under one of the analyses
    weighting multiple time series to obtain a composite
    scaling process.

    Args:
        analysis_paths: Path for the runs
        countries: The countries identifiers
        analysis_type: g_mob or an OxCGRT analysis type

    Returns:
        The figure
    """
    n_cols = 4
    n_rows = int(np.ceil((len(countries) + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=[10, 8 * n_rows / 3])
    fig.tight_layout()

    x_vals = np.linspace(-0.1, 1.1, 200)
    flat_axes = np.atleast_1d(axes).ravel()
    last_country_row = (len(countries) - 1) // n_cols
    for c, iso3 in enumerate(countries):

        # Get weights
        idata = az.from_netcdf(job_path[iso3][analysis_type] / "idata_filtered.nc")
        weights = idata.posterior["ts_weights"].to_dataframe().unstack("ts_weights_dim_0")
        weights.columns = get_oxcgrt_weight_cols(weights.shape[1])

        # Plot
        ax = flat_axes[c]
        for pol in weights.columns:
            kde = gaussian_kde(weights[pol])
            colour = OXCGRT_LOCATION_LINE_CMAP.get(pol, "gray")
            label = LOCATION_NAME_MAP[pol]
            ax.plot(x_vals, kde(x_vals), label=label, color=colour)
            ax.fill_between(x_vals, kde(x_vals), alpha=0.05, color=colour)

        # Extra cosmetics
        country_name = get_country_name(iso3)
        ax.set_title(country_name)
        ax.set_xticks(np.linspace(0.0, 1.0, 3))
        ax.set_yticks([])
        ax.tick_params(labelsize=10)
        if c // n_cols != last_country_row:
            ax.tick_params(axis="x", labelbottom=False)
        legend = ax.legend()
        legend.set_visible(False)

    # Legend on blank axis (always reserved as countries + 1)
    handles, labels = flat_axes[0].get_legend_handles_labels()
    legend_ax_idx = len(countries)
    legend = flat_axes[legend_ax_idx].legend(handles=handles, labels=labels, loc="center")

    # Turn off unused axes, including the legend panel
    for ax in flat_axes[legend_ax_idx:]:
        ax.axis("off")

    plt.close()
    return fig


def plot_manuscript_policy_weight_figure(
    analysis_paths: Dict[str, Dict[str, Path]],
    kde_countries: List[str],
    summary: pd.DataFrame,
    countries_by_cont: Dict[str, List[str]],
    analysis_type: str = "oxcgrt_floored",
    n_kde_cols: int = 2,
    max_dev: float = 2.5,
    row_mm: float = 3.3,
) -> plt.figure:
    """Two-panel manuscript figure of OxCGRT policy weights.

    Panel A shows policy-weight posterior KDEs for exemplar countries
    (continent rows, n_kde_cols countries per continent). Panel B shows
    the boundary-mass log-odds B of each weight for all countries in
    countries_by_cont. Policy colours from panel A are repeated as a strip
    above the panel B columns.

    Args:
        analysis_paths: Paths for the runs by country / analysis
        kde_countries: ISO3 codes for panel A in row-major order, ordered as
            continent rows (CONT_CMAP order, excluding Oceania)
        summary: Output of get_policy_weight_summary
        countries_by_cont: Continent code to ordered ISO3 lists for panel B
        analysis_type: Weighted policy analysis type
        n_kde_cols: Number of panel A columns (countries per continent)
        max_dev: Symmetrical colour-scale limit for B
        row_mm: Vertical space per country row of panel B in millimetres

    Returns:
        The figure
    """
    plt.style.use("default")
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.sans-serif"] = ["Arial"]

    policies = OXCGRT_COLMAP["custom"]
    blocks = [(c, countries_by_cont[c]) for c in CONT_CMAP if countries_by_cont.get(c)]
    n_countries = sum(len(group) for _, group in blocks)
    top_mm, bottom_mm, gap_mm = 30.0, 24.0, 2.5
    fig_w = 180 * MM
    fig_h_mm = top_mm + row_mm * n_countries + gap_mm * (len(blocks) - 1) + bottom_mm
    fig = plt.figure(figsize=(fig_w, fig_h_mm * MM))
    top = 1.0 - top_mm / fig_h_mm
    bottom = bottom_mm / fig_h_mm

    # Panel A: policy-weight posterior densities for exemplar countries
    n_kde_rows = int(np.ceil(len(kde_countries) / n_kde_cols))
    kde_grid = fig.add_gridspec(
        n_kde_rows,
        n_kde_cols,
        left=0.07,
        right=0.47,
        top=1.0 - 10.0 / fig_h_mm,
        bottom=bottom,
        hspace=0.22,
        wspace=0.08,
    )
    x_vals = np.linspace(-0.05, 1.05, 200)
    kde_axes = []
    with plt.style.context("ggplot"):
        for c, iso3 in enumerate(kde_countries):
            r, col = divmod(c, n_kde_cols)
            ax = fig.add_subplot(kde_grid[r, col], sharex=kde_axes[0] if kde_axes else None)
            kde_axes.append(ax)
            weights = get_weight_posts(analysis_paths[iso3][analysis_type], analysis_type)
            for pol in weights.columns:
                kde = gaussian_kde(weights[pol])
                colour = OXCGRT_LOCATION_LINE_CMAP.get(pol, "gray")
                ax.plot(x_vals, kde(x_vals), color=colour, label=OXCGRT_LOCS[pol], linewidth=1.0)
                ax.fill_between(x_vals, kde(x_vals), alpha=0.05, color=colour)
            ax.set_title(get_country_short_name(iso3), fontsize=8, pad=3)
            ax.set_ylim(bottom=0.0)
            ax.set_yticks([])
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.tick_params(labelsize=7)
            if r < n_kde_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r"$\omega$", fontsize=8, labelpad=1)

    continents = [c for c in CONT_CMAP if c != "OC"]
    for ax, cont in zip(kde_axes[::n_kde_cols], continents):
        ax.annotate(
            pc.convert_continent_code_to_continent_name(cont),
            xy=(0.0, 0.5),
            xycoords="axes fraction",
            xytext=(-6, 0),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="center",
            fontsize=9,
        )
    handles, labels = kde_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.27, 0.0),
    )

    # Panel B: boundary-mass log-odds of policy weights for all countries
    mat_grid = fig.add_gridspec(
        len(blocks),
        1,
        left=0.67,
        right=0.98,
        top=top,
        bottom=bottom,
        height_ratios=[len(group) for _, group in blocks],
        hspace=gap_mm / row_mm / (n_countries / len(blocks)),
    )
    mat_axes = []
    for i_block, (cont, group) in enumerate(blocks):
        ax = fig.add_subplot(mat_grid[i_block], sharex=mat_axes[0] if mat_axes else None)
        mat_axes.append(ax)
        tilts = summary.loc[group, policies].to_numpy(dtype=float)
        img = ax.imshow(tilts, cmap="RdBu_r", vmin=-max_dev, vmax=max_dev, aspect="auto")
        ax.set_yticks(range(len(group)), [get_country_short_name(i) for i in group])
        ax.set_xticks(np.arange(len(policies) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(group) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.5)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="x", which="major", top=False, bottom=False, labeltop=False, labelbottom=False)

    # Policy names on top, with a colour strip linking columns to panel A
    top_ax = mat_axes[0]
    top_ax.tick_params(axis="x", which="major", labeltop=True, pad=9)
    top_ax.set_xticks(range(len(policies)), [OXCGRT_LOCS[p] for p in policies], rotation=55.0, ha="left", fontsize=7)
    for i_pol, pol in enumerate(policies):
        top_ax.add_patch(
            Rectangle(
                (i_pol - 0.42, -1.25),
                0.84,
                0.55,
                color=OXCGRT_LOCATION_LINE_CMAP.get(pol, "gray"),
                clip_on=False,
                linewidth=0,
            )
        )

    # Continent labels to the left of the country names, aligned across blocks
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    label_left = min(
        inv.transform(lab.get_window_extent(renderer))[0, 0]
        for ax in mat_axes
        for lab in ax.get_yticklabels()
    )
    stagger = {"NA": -0.025}
    for ax, (cont, _) in zip(mat_axes, blocks):
        bbox = ax.get_position()
        fig.text(
            label_left - 0.012 + stagger.get(cont, 0.0),
            (bbox.y0 + bbox.y1) / 2,
            pc.convert_continent_code_to_continent_name(cont),
            ha="right",
            va="center",
            fontsize=9,
            rotation=90,
        )

    mat_left, mat_right = mat_axes[0].get_position().x0, mat_axes[0].get_position().x1
    cax = fig.add_axes([mat_left, 11.0 / fig_h_mm, mat_right - mat_left, 2.5 / fig_h_mm])
    bar = fig.colorbar(img, cax=cax, orientation="horizontal")
    bar.set_label(r"$B=\log\!\left[P(\omega>0.9)/P(\omega<0.1)\right]$", fontsize=8)
    bar.ax.tick_params(labelsize=7)

    # Panel letters
    for letter, x in (("A", 0.01), ("B", label_left - 0.07)):
        fig.text(x, 1.0 - 4.0 / fig_h_mm, letter, fontsize=11, fontweight="bold", va="top")

    plt.close()
    return fig


def compare_proc_mob(
    analysis_paths: Dict[str, Dict[str, Path]],
    countries: List[str],
    n_cols: int,
    mob_location: str,
) -> plt.Figure:
    """Plot comparison of
    transmission scaling to mobility location.

    Args:
        analysis_paths: Paths for the runs
        countries: Requested countries to plot
        n_cols: Number of subplot columns for the figure
        mob_location: The name of the mobility location

    Returns:
        The figure
    """
    fig, axes = get_standard_subplot(len(countries), n_cols)
    mob_source = MOB_LOCATION_SOURCE_MAP[mob_location]
    mob_name = MOB_LOCATION_NAME_MAP[mob_location]
    title = f"Estimated transmission scaling (without mobility) versus {mob_name} mobility"
    fig.suptitle(title, fontsize=14, y=1.0)
    flat_axes = axes.ravel()
    for c, iso3 in enumerate(countries):
        ax = flat_axes[c]
        country = get_country_name(iso3)
        ax.set_title(country)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=70)

        # Transmission scaling process plotting
        a_paths = analysis_paths[iso3]
        proc_samples = pd.read_hdf(a_paths["no_scaling"] / "spaghetti.h5")["process"]
        centiles = proc_samples.quantile([0.025, 0.5, 0.975], axis=1).T
        ax.plot(centiles.index, centiles[0.5], label="process", color="navy", linewidth=2.0)
        ax.fill_between(centiles.index, centiles[0.025], centiles[0.975], alpha=0.1, color="navy")

        # Mobility
        mob = get_requested_scaler(iso3, mob_source, mob_location)
        mobility = mob.loc[(centiles.index[0] < mob.index) & (mob.index < centiles.index[-1])]
        if mobility.isna().sum() / len(mobility) > 0.5:
            mob_name = MOB_LOCATION_NAME_MAP[mob_location]
            msg = f"Note, {mob_name} largely missing for {country} during the analysis period."
            display(Markdown(msg))
        smoothed_mob = mobility.rolling(7, center=True).mean().dropna()
        colour = (
            G_MOB_LOCATION_CMAP[mob_location]
            if mob_source == "g_mob"
            else MOB_SOURCE_COLOURS[mob_location]
        )
        ax.plot(smoothed_mob.index, smoothed_mob, color=colour, linewidth=2.0)

    # Switch off unused axes
    for ax in flat_axes[c + 1 :]:
        ax.set_axis_off()

    fig.tight_layout()
    plt.close()
    return fig


def compare_proc_pol(
    job_path: Path,
    countries: List[str],
    n_cols: int,
) -> plt.Figure:
    """Plot comparison of
    transmission scaling to policy indices.

    Args:
        job_path: Path for the runs
        countries: Requested countries to plot
        n_cols: Number of subplot columns for the figure

    Returns:
        The figure
    """
    fig, axes = get_standard_subplot(len(countries), n_cols)
    title = f"Estimated transmission scaling (without scaling) versus policy scaling"
    fig.suptitle(title, fontsize=14, y=1.0)
    flat_axes = axes.ravel()
    data = get_oxcgrt_data()

    for c, iso3 in enumerate(countries):
        ax = flat_axes[c]
        country = get_country_name(iso3)
        ax.set_title(country)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=70)

        # Transmission scaling process plotting
        proc_samples = pd.read_hdf(job_path[iso3]["no_scaling"] / "spaghetti.h5")["process"]
        centiles = proc_samples.quantile([0.025, 0.5, 0.975], axis=1).T
        ax.plot(centiles.index, centiles[0.5], color="navy", linewidth=2.0)
        ax.fill_between(centiles.index, centiles[0.025], centiles[0.975], alpha=0.1, color="navy")

        # Policies
        pol = find_oxcgrt_country_data(iso3, data)
        filt_pol = pol[get_rel_oxcgrt_cols("M", pol)]
        scaled_pol = scale_oxcgrt_pols(filt_pol)
        filtered_pol = scaled_pol.loc[
            (centiles.index[0] < scaled_pol.index) & (scaled_pol.index < centiles.index[-1])
        ]
        for index, cols in OXCGRT_COLMAP.items():
            pol_vals = filtered_pol[cols]
            ax.plot(pol_vals.index, 1.0 - pol_vals.mean(axis=1), linewidth=2.0, label=index)

        # Add legend for first plot
        if c == 0:
            ax.legend()

    # Switch off unused axes
    for ax in flat_axes[c + 1 :]:
        ax.set_axis_off()

    fig.tight_layout()
    plt.close()
    return fig


def get_manuscript_proc_panel_countries(
    prop_better: Dict[str, float],
    n_per_cont: int = 3,
    seed: int = 42,
) -> Tuple[List[str], pd.DataFrame]:
    """Select manuscript panel countries from the dispersion comparison.

    For each continent except Oceania, split the continent's countries into
    n_per_cont equal-sized groups by P(residual-process dispersion lower
    under OxCGRT floored scaling than under no scaling), the quantity mapped
    in Figure 3, then draw one country at random from each group.
    Countries are ordered from the highest to the lowest group.

    Args:
        prop_better: ISO3 to P(dispersion improved vs baseline)
        n_per_cont: Number of groups (and so countries) per continent
        seed: Seed for the random draw within each group

    Returns:
        Ordered panel ISO3 list (rows = continents, cols = groups) and
        a dataframe describing the selection
    """
    rng = np.random.default_rng(seed)
    countries_by_cont = get_countries_by_continent(list(prop_better))
    continents = [c for c in CONT_CMAP if c != "OC"]
    selection = []
    for cont in continents:
        cont_probs = pd.Series({c: prop_better[c] for c in countries_by_cont[cont]})
        groups = pd.qcut(cont_probs.rank(method="first"), n_per_cont, labels=False)
        for group in reversed(range(n_per_cont)):
            pool = sorted(groups.index[groups == group])
            iso3 = str(rng.choice(pool))
            selection.append(
                {
                    "continent": pc.convert_continent_code_to_continent_name(cont),
                    "group": n_per_cont - group,
                    "iso3": iso3,
                    "country": get_country_name(iso3),
                    "prop_better": prop_better[iso3],
                }
            )

    selection_df = pd.DataFrame(selection)
    return selection_df["iso3"].tolist(), selection_df


def style_manuscript_proc_grid(
    fig: plt.Figure,
    analysis_paths: Dict[str, Dict[str, Path]],
    panel_countries: List[str],
    n_cols: int = 3,
    col_titles: Optional[List[str]] = None,
) -> plt.Figure:
    """Apply shared manuscript styling to a residual-process country grid.

    Caps each panel y-limit from the taller of the no_scaling /
    oxcgrt_floored residual medians, drops ticks, and adds continent row
    labels, with optional column footer titles.

    Args:
        fig: Figure from compare_proc_pol / compare_proc_versus_weighted
        analysis_paths: Paths for the runs
        panel_countries: ISO3 codes in panel order
        n_cols: Number of subplot columns
        col_titles: Optional footer labels for the bottom row of panels

    Returns:
        The styled figure
    """
    fig.suptitle("")
    continents = [c for c in CONT_CMAP if c != "OC"]
    row_titles = [pc.convert_continent_code_to_continent_name(c) for c in continents]

    for ax, iso3 in zip(fig.axes, panel_countries):
        ax.set_title(get_country_short_name(iso3))
        proc_maxes = []
        for analysis in ("no_scaling", "oxcgrt_floored"):
            proc = pd.read_hdf(analysis_paths[iso3][analysis] / "spaghetti.h5")["process"]
            proc_maxes.append(proc.quantile(0.5, axis=1).max())
        ax.set_ylim(top=min(max(proc_maxes) * 1.25, ax.get_ylim()[1]))
        ax.set_xticks([])
        ax.set_yticks([])

    _, height = fig.get_size_inches()
    fig.set_size_inches(180 * MM, height * 180 * MM / 12.0)
    for ax in fig.axes:
        ax.title.set_fontsize(7)
        for line in ax.lines:
            line.set_linewidth(1.2)
        legend = ax.get_legend()
        if legend is not None:
            handles = legend.legend_handles
            labels = [t.get_text() for t in legend.get_texts()]
            ax.legend(
                handles,
                labels,
                fontsize=6,
                labelspacing=0.15,
                handlelength=1.2,
                handletextpad=0.4,
                borderpad=0.25,
                borderaxespad=0.25,
            )

    fig.tight_layout()
    if col_titles:
        for ax, title in zip(fig.axes[-n_cols:], col_titles):
            bbox = ax.get_position()
            fig.text(
                (bbox.x0 + bbox.x1) / 2,
                bbox.y0 - 0.03,
                title,
                ha="center",
                va="bottom",
                fontsize=9,
            )
    for ax, title in zip(fig.axes[::n_cols], row_titles):
        bbox = ax.get_position()
        fig.text(
            bbox.x0 - 0.01,
            (bbox.y0 + bbox.y1) / 2,
            title,
            ha="right",
            va="center",
            fontsize=9,
            rotation=90,
        )
    return fig


def compare_proc_versus_weighted(
    analysis_paths: Path,
    countries: List[str],
    n_samples: int,
    n_cols: int,
    analysis_type: str,
    flat_average: bool,
    assumed_floor: float=0.5,
) -> plt.Figure:
    """Plot comparison of reconstructed policy/mobility scaling to
    the residual transmission scaling process.

    Args:
        analysis_paths: Paths for the runs
        countries: Requested countries to plot
        n_samples: Number of samples from posterior weights/effects to create composite series
        n_cols: Number of subplot columns for the figure
        analysis_type: The analysis identifier, including oxcgrt_independent
        flat_average: Whether to use the actual weights or just assume a flat average across all domains
        assumed_floor: The floor to use if doing a flat average

    Returns:
        The figure
    """
    fig, axes = get_standard_subplot(len(countries), n_cols)
    flat_axes = axes.ravel()
    analysis_name = ANALYSIS_NAMES[analysis_type]

    for c, iso3 in enumerate(countries):
        c_path = analysis_paths[iso3]
        ax = flat_axes[c]
        ax.set_title(get_country_name(iso3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=70)

        # Residual transmission process under no mobility configuration
        proc_samples = pd.read_hdf(c_path["no_scaling"] / "spaghetti.h5")["process"]
        centiles = proc_samples.quantile([0.025, 0.5, 0.975], axis=1).T
        ax.plot(centiles.index, centiles[0.5], color="navy", linewidth=2.0, label="baseline residual")
        ax.fill_between(centiles.index, centiles[0.025], centiles[0.975], alpha=0.1, color="navy")

        # Get the weighted scaling process and plot
        a_path = c_path[analysis_type]
        scale_ts = get_smoothed_trunc_scale_ts(iso3, centiles.index[0], centiles.index[-1], analysis_type)
        colour = MOB_SOURCE_COLOURS[analysis_type]
        label = f"{analysis_name} scaling"
        if analysis_type == "oxcgrt_independent":
            weights = get_weight_posts(a_path, analysis_type)
            mob_quants = get_indep_cgrt_quants(scale_ts, weights, n_samples)
            ax.plot(mob_quants[0.5], color=colour, linewidth=2.0, label=label)
            ax.fill_between(mob_quants.index, mob_quants[0.025], mob_quants[0.975], alpha=0.1, color=colour)
        elif flat_average:
            mean_ts = scale_ts.mean(axis=1)
            if analysis_type in OXCGRT_ANALYSIS_TYPES:
                mean_ts = 1.0 - mean_ts
            flat_average_ts = mean_ts * (1.0 - assumed_floor) + assumed_floor
            ax.plot(flat_average_ts, color=colour, linewidth=2.0, alpha=0.6)
        else:
            idata = az.from_netcdf(a_path / "idata_filtered.nc")
            weights = get_weight_posts(a_path, analysis_type)
            floors = idata.posterior["scale_floor"].to_dataframe()["scale_floor"]
            mob_quants = get_cgrt_quants(scale_ts, weights, floors, n_samples)
            ax.plot(mob_quants[0.5], color=colour, linewidth=2.0, label=label)
            ax.fill_between(mob_quants.index, mob_quants[0.025], mob_quants[0.975], alpha=0.1, color=colour)
        if c == 0:
            ax.legend()

    for ax in flat_axes[c + 1 :]:
        ax.set_axis_off()

    fig.tight_layout()
    plt.close()
    return fig


def plot_select_proc_mob(
    analysis_paths: Dict[str, Dict[str, Path]],
    panels: List[List[List[str]]],
    n_samples: int,
) -> plt.figure:
    """Plot selected comparisons between mobility
    and the residual transmission scaling.

    Args:
        analysis_paths: Paths for the runs
        panels: The comparisons to plot

    Returns:
        The figure
    """
    fig, axes = plt.subplots(4, 9, figsize=[180 * MM, 100 * MM])
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.sans-serif"] = ["Arial"]
    for c, col in enumerate(panels):
        for r, row in enumerate(col):

            # Gather data
            mob_location, country = row
            iso3 = to_iso3(country)
            country_name = (
                SHORT_COUNTRY_NAMES[country] if country in SHORT_COUNTRY_NAMES else country
            )
            mob_source = mob_location if mob_location in FB_ANALYSIS_TYPES else "g_mob"

            # Plot residual transmission scaling
            proc_samples = pd.read_hdf(analysis_paths[iso3]["no_scaling"] / "spaghetti.h5")["process"]
            centiles = proc_samples.quantile([0.025, 0.5, 0.975], axis=1).T
            ax = axes[r, c]
            ax.plot(centiles.index, centiles[0.5], label="process", color="navy", linewidth=1.0)
            ax.fill_between(
                centiles.index, centiles[0.025], centiles[0.975], alpha=0.1, color="navy"
            )

            if "weighted" in mob_location:

                # Get the mobility data
                smoothed_mob = get_smoothed_trunc_scale_ts(
                    iso3, centiles.index[0], centiles.index[-1]
                )

                # Get the Google mobility weight posteriors and quantiles of weighted series
                params = get_weight_posts(analysis_paths[iso3]["g_mob"], "g_mob")
                mob_quants = get_g_mob_quants(smoothed_mob, params, n_samples)

                # Plot the weighted Google mobility distribution
                ax.plot(mob_quants[0.5], color="green", linewidth=1.0)
                ax.fill_between(
                    mob_quants.index,
                    mob_quants[0.025],
                    mob_quants[0.975],
                    alpha=0.15,
                    color="green",
                )

            else:
                mob = get_requested_scaler(iso3, mob_source, mob_location)
                mobility = mob.loc[
                    (centiles.index[0] < mob.index) & (mob.index < centiles.index[-1])
                ]
                smoothed_mob = mobility.rolling(7, center=True).mean().dropna()
                colour = (
                    G_MOB_LOCATION_CMAP[mob_location]
                    if mob_source == "g_mob"
                    else MOB_SOURCE_COLOURS[mob_source]
                )
                ax.plot(smoothed_mob.index, smoothed_mob, color=colour, linewidth=1.0)

            # Finish cosmetics
            ax.set_title(country_name, fontsize=6, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])

            # Column titles
            if r == 0:
                mob_source_name = MOB_LOCATION_ABBREVS[mob_location]
                bbox = ax.get_position()
                fig.text(
                    (bbox.x0 + bbox.x1) / 2.0,
                    bbox.y1 + 0.04,
                    mob_source_name,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    fontweight="bold",
                )
    fig.subplots_adjust(wspace=0.16, hspace=0.19)

    plt.close()
    return fig


def plot_exponent_dispersion_comparison(
    analysis_paths: Dict[str, Dict[str, Path]],
    ratio_dists: Dict[str, pd.DataFrame],
) -> plt.figure:
    """Scatter the mobility exponent against
    the change in the transmission scaling dispersion.

    Args:
        analysis_paths: The paths to the analyses
        ratio_dists: The posteriors of the dispersion ratio

    Returns:
        The figure
    """
    fig, axes = plt.subplots(4, 1, figsize=[88 * MM, 200 * MM], sharex=True)

    all_countries = analysis_paths.keys()
    analyses = ["g_mob"] + FB_ANALYSIS_TYPES
    for m, mob_source in enumerate(analyses):
        mob_name = ANALYSIS_NAMES[mob_source]
        ax = axes[m]
        ax.set_title(mob_name, fontsize=7)

        # Gather data
        idatas, _ = get_idatas_for_analysis_type(analysis_paths, all_countries, mob_source)
        plot_df = pd.DataFrame(
            {
                "mobility exponent": {
                    c: float(d.posterior["mob_exp"].median()) for c, d in idatas.items()
                },  # FIXME: Not OxCGRT compatible
                "dispersion ratio": get_median_ratios(ratio_dists, mob_source),
                "GDP per capita": get_gdps(2020),
                "population (millions)": {c: get_country_pop(c) / 1e6 for c in all_countries},
            }
        )

        # Plot
        sns.scatterplot(
            x="dispersion ratio",
            y="mobility exponent",
            hue="GDP per capita",
            size="population (millions)",
            data=plot_df,
            sizes=(5, 100),
            ax=ax,
            edgecolors="k",
            palette=sns.color_palette("Reds", as_cmap=True),
        )
        ax.xaxis.label.set_fontsize(6)
        ax.yaxis.label.set_fontsize(6)
        ax.tick_params(labelsize=5)
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()

    ax.tick_params(axis="x", labelbottom=True)
    ax.xaxis.label.set_visible(True)

    # Sort out legend
    ax = axes[-1]
    ax.legend(handles=handles, labels=labels, loc="center", ncol=2, fontsize=5)
    ax.axis("off")

    plt.close()
    return fig


def plot_exponent_dispersion_comparison_interactive(
    analysis_paths: Dict[str, Dict[str, Path]],
    mob_source: str,
    ratio_dists: Dict[str, pd.DataFrame],
) -> go.Figure:
    """Equivalent plot to the previous function,
    but using plotly to create an interactive version.

    Args:
        analysis_paths: The paths to the analyses
        mob_source: Mobility analysis type
        ratio_dists: The posteriors of the dispersion ratio

    Returns:
        The plotly interactive figure
    """
    countries = analysis_paths.keys()
    idatas, _ = get_idatas_for_analysis_type(analysis_paths, countries, mob_source)
    plot_df = pd.DataFrame(
        {
            "mobility exponent": {
                c: float(d.posterior["scale_exp"].median()) for c, d in idatas.items()
            },
            "dispersion ratio": get_median_ratios(ratio_dists, mob_source),
            "GDP per capita": get_gdps(2020),
            "population (millions)": {c: get_country_pop(c) / 1e6 for c in countries},
        },
    )
    plot_df["country name"] = plot_df.index.to_series().apply(get_country_name)
    plot_df.loc[plot_df["population (millions)"].isna(), "population (millions)"] = 0.0

    fig = go.Figure(
        layout={
            "width": 750,
            "height": 600,
            "plot_bgcolor": "#F0F0F0",
            "title": {"text": ANALYSIS_NAMES[mob_source], "xanchor": "center", "x": 0.5},
            "xaxis_title": "dispersion ratio",
            "yaxis_title": "mobility exponent",
        }
    )
    hover_template = "%{text}<br>disp ratio: %{x:.2f}<br>mob exp: %{y:.2f}<extra></extra>"
    fig.add_trace(
        go.Scatter(
            x=plot_df["dispersion ratio"],
            y=plot_df["mobility exponent"],
            mode="markers",
            text=plot_df["country name"],
            hoverinfo="text",
            marker=dict(
                size=plot_df["population (millions)"],
                line=dict(width=1.0, color="black"),
                color=plot_df["GDP per capita"],
                sizemode="area",
                sizemin=4.0,
                sizeref=2.5,
                colorscale="reds",
            ),
            hovertemplate=hover_template,
        ),
    )
    return fig


def plot_inclusion(
    world: GeoDataFrame,
) -> plt.figure:
    """Plot inclusion status of countries based on mobility.

    Args:
        world: Countries of the world Geopandas dataframe

    Returns:
        The figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(20, 10))
    ax.set_xticks([])
    ax.set_yticks([])
    world.plot(
        ax=ax, color=world["status"].map(INCLUSION_COLOURS), edgecolor="black", linewidth=0.2
    )
    world[world["included"]].geometry.centroid.plot(ax=ax, color="red", marker="o", markersize=50)
    return fig


def plot_continent_grouping(world: GeoDataFrame):
    """Plot the countries of the world shaded according to
    continent grouping.

    Args:
        world: The GeoPandas dataframe with the continent specified

    Returns:
        The figure
    """
    fig, ax = plt.subplots(1, 1, figsize=[12, 9])

    # Plot
    world.plot(ax=ax, column="continent", figsize=[20, 8], cmap="Pastel1", legend=True)
    world.boundary.plot(ax=ax, color="black", linewidth=0.4)

    # Tidy up cosmetics
    ax.set_xticks([])
    ax.set_yticks([])
    leg = ax.get_legend()
    leg.set_bbox_to_anchor((0.22, 0.55))

    plt.close()
    return fig


def plot_analysis_inclusion_map(
    included_iso3s: List[str],
) -> plt.figure:
    """World map of countries included in the OxCGRT analyses.

    Args:
        included_iso3s: ISO3 codes for included countries

    Returns:
        The figure
    """
    plt.style.use("default")
    world = get_world_shp()
    world["geometry"] = world.simplify(tolerance=0.1, preserve_topology=True)
    world["included"] = world["ISO_A3"].isin(included_iso3s)

    fig, ax = plt.subplots(1, 1, figsize=[180 * MM, 90 * MM])
    world[~world["included"]].plot(ax=ax, color="lightgrey", edgecolor="white", linewidth=0.2)
    world[world["included"]].plot(ax=ax, color="#2c7fb8", edgecolor="white", linewidth=0.2)
    missing = world[world["ISO_A3"].isna() | (world["ISO_A3"] == "-99")]
    missing.plot(ax=ax, facecolor="white", edgecolor="none", hatch="//")
    world.boundary.plot(ax=ax, color="black", linewidth=0.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.close()
    return fig


def plot_custom_oxcgrt_domains(
    iso3: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> plt.figure:
    """Vertical stack of custom OxCGRT policy domains for a single country.

    Args:
        iso3: Country identifier
        start: Analysis period start date
        end: Analysis period end date

    Returns:
        The figure
    """
    plt.style.use("default")
    policies = OXCGRT_COLMAP["custom"]
    pol = get_oxcgrt(iso3, "custom").loc[start:end]
    n = len(policies)
    figsize = [60 * MM, 12 * MM * n]
    fig, axes = plt.subplots(n, 1, figsize=figsize, sharex=True, gridspec_kw={"hspace": 0.15})
    for ax, code in zip(axes, policies):
        colour = OXCGRT_LOCATION_CMAP[code]
        ax.fill_between(pol.index, 0.0, pol[code], color=colour, alpha=0.35, linewidth=0.0)
        ax.plot(pol.index, pol[code], color=colour, linewidth=1.2)
        ax.set_xticks([])
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([])
        ax.set_ylabel(OXCGRT_LOCS[code], fontsize=7, rotation=0, ha="right", va="center")
        ax.yaxis.set_label_coords(-0.02, 0.5)
        ax.tick_params(axis="y", labelsize=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.close()
    return fig


def plot_dispersion_evidence_figure(
    disp_posts: Dict[str, pd.DataFrame],
    prop_better: Dict[str, float],
    exemplar_iso3s: List[str],
    analysis_type: str = "oxcgrt_floored",
    baseline: str = "no_scaling",
) -> plt.figure:
    """Choropleth of P(dispersion improved) with exemplar posterior KDEs.

    Panel layout is a world map of the probability that residual-process
    dispersion is lower under the scaled analysis than under baseline,
    beside stacked kernel density comparisons for a few selected countries.
    Values above 0.5 favour scaling.

    Args:
        disp_posts: dispersion_proc posterior samples by country-analysis combination
        prop_better: ISO3 to P(dispersion improved vs baseline)
        exemplar_iso3s: Countries for the side KDE panels (top to bottom)
        analysis_type: Scaled analysis for the map and KDEs
        baseline: Baseline analysis for the KDEs

    Returns:
        The composed figure
    """
    plt.style.use("default")
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.sans-serif"] = ["Arial"]

    vmin, vmax, cmap = 0.0, 1.0, "RdGy_r"
    world = get_world_shp()
    world["prop_better"] = world["ISO_A3"].map(prop_better)
    avail = world[world["prop_better"].notna()]
    unavail = world[world["prop_better"].isna()]
    n_ex = len(exemplar_iso3s)

    # Explicit positions so the colourbar shares the map's vertical span
    # (equal-aspect geography otherwise leaves tall empty padding).
    # Match landscape manuscript size used by Figure 4.
    fig_w, fig_h = 270 * MM, 100 * MM
    fig = plt.figure(figsize=[fig_w, fig_h])
    map_left, map_bottom, map_height = 0.06, 0.08, 0.86
    map_width = map_height * (fig_h / fig_w) * 2.05
    cbar_left = map_left + map_width + 0.01
    cbar_width = 0.015
    kde_left = cbar_left + cbar_width + 0.04
    kde_width = 0.98 - kde_left
    kde_gap = 0.03
    title_band = 0.055

    map_ax = fig.add_axes([map_left, map_bottom, map_width, map_height])
    cax = fig.add_axes([cbar_left, map_bottom, cbar_width, map_height])

    avail.plot(column="prop_better", ax=map_ax, cmap=cmap, legend=False, vmin=vmin, vmax=vmax)
    unavail.plot(ax=map_ax, color="w", hatch="///", edgecolor="whitesmoke", linewidth=0.0)
    world["small"] = world.geometry.area < 2.5
    world["centroid"] = world.geometry.centroid
    world[world["small"]].set_geometry("centroid").plot(
        ax=map_ax,
        markersize=6.5,
        column="prop_better",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolor="black",
        linewidth=0.4,
        zorder=3,
    )
    world.boundary.plot(ax=map_ax, color="black", linewidth=0.25)
    map_ax.set_aspect("equal", adjustable="box")
    map_ax.set_xticks([])
    map_ax.set_yticks([])

    # Align colourbar and side panels to the final equal-aspect map box
    fig.canvas.draw()
    map_pos = map_ax.get_position()
    cax.set_position([cbar_left, map_pos.y0, cbar_width, map_pos.height])
    cbar = fig.colorbar(
        ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap),
        cax=cax,
    )
    cbar.ax.tick_params(labelsize=9)

    kde_height = (map_pos.height - n_ex * title_band - (n_ex - 1) * kde_gap) / n_ex
    kde_axes = []
    for i in range(n_ex):
        top = map_pos.y1 - i * (title_band + kde_height + kde_gap)
        ax = fig.add_axes([kde_left, top - title_band - kde_height, kde_width, kde_height])
        kde_axes.append(ax)

    analyses = [baseline, analysis_type]
    colours = [MOB_SOURCE_COLOURS[a] for a in analyses]
    for ax, iso3 in zip(kde_axes, exemplar_iso3s):
        likes = disp_posts[iso3][analyses].rename(columns=MOB_SOURCE_ABBREVS)
        sns.kdeplot(
            likes,
            fill=True,
            ax=ax,
            palette=colours,
            alpha=0.1,
            linewidth=2.0,
            common_norm=False,
            legend=False,
        )
        ax.vlines(likes.median(), 0, 0.1, colors=colours, transform=ax.get_xaxis_transform())
        p_better = prop_better[iso3]
        ax.set_title(f"{get_country_name(iso3)} ({p_better:.2f})", fontsize=10, pad=2)
        ax.set_xlim(0, likes.quantile(0.999).max())
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.set_xlabel("")

    legend_handles = [
        Patch(facecolor=colours[i], edgecolor=colours[i], alpha=0.35, label=MOB_SOURCE_ABBREVS[a])
        for i, a in enumerate(analyses)
    ]
    kde_axes[-1].legend(
        handles=legend_handles,
        fontsize=7,
        frameon=False,
        loc="upper right",
        borderaxespad=0.2,
        handlelength=1.0,
        handletextpad=0.4,
        labelspacing=0.12,
    )

    for ax in kde_axes:
        ax.xaxis.set_major_locator(mpl.ticker.NullLocator())
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, length=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.close()
    return fig


COUNTRY_GROUPINGS = {
    "North America": [
        "CAN",
        "USA",
        "MEX",
        "SLV",
        "HND",
        "CRI",
        "PAN",
        "DOM",
        "HTI",
        "JAM",
        "PRI",
        "ABW",
        "BHS",
    ],
    "South America": ["VEN", "COL", "GUY", "SUR", "GUF", "BRA", "PRY", "URY", "ARG", "CHL", "PER"],
    "Western Europe": ["IRL", "GBR", "FRA", "BEL", "LUX", "NLD", "CHE"],
    "Northern Europe": ["DNK", "NOR", "SWE", "FIN", "EST", "LVA", "LTU"],
    "Southern Europe": [
        "PRT",
        "ESP",
        "ITA",
        "MLT",
        "SVN",
        "HRV",
        "BIH",
        "SRB",
        "MKD",
        "ALB",
        "GRC",
    ],
    "Eastern Europe": ["POL", "CZE", "SVK", "HUN", "ROU", "BGR", "BLR", "UKR", "MDA", "RUS"],
    "Northern Africa": ["MAR", "DZA", "TUN", "LBY", "EGY"],
    "West Africa": ["CPV", "SEN", "GNB", "GIN", "LBR", "CIV", "TGO", "BEN", "BFA", "MLI", "NGA"],
    "Southern Africa": ["ZAF", "LSO", "ZWE", "ZMB", "MWI", "MOZ", "AGO", "MDG"],
    "Central & East Africa": ["STP", "GNQ", "GAB", "COG", "CMR", "RWA", "KEN", "ETH"],
    "Western Asia": [
        "TUR",
        "GEO",
        "LBN",
        "ISR",
        "JOR",
        "IRQ",
        "YEM",
        "SAU",
        "KWT",
        "BHR",
        "QAT",
        "ARE",
        "OMN",
    ],
    "Southern Asia": ["AFG", "PAK", "IND", "NPL", "LKA", "BGD"],
    "Eastern/South-eastern Asia": ["JPN", "KOR", "PHL", "MYS", "IDN"],
    "Oceania, Singpore": [
        "AUS",
        "NZL",
        "FJI",
        "SGP",
    ],
}


def get_avail_groupings(
    avail_countries: List[str],
) -> Dict[str, List[str]]:
    """Get the countries from the above grouping scheme
    that are actually available.

    Args:
        avail_countries: The countries that are available

    Returns:
        The revised grouping
    """
    avail_grouping = {}
    for region, countries in COUNTRY_GROUPINGS.items():
        cs = [c for c in countries if c in avail_countries]

        # Don't include the region if there are no countries
        if cs:
            avail_grouping[region] = cs
    return avail_grouping


def plot_mob_exp_violins(
    mob_source: str,
    mob_exp_df: pd.DataFrame,
    ratios: Dict[str, float],
) -> plt.figure:
    """Plot the mobility exponent distributions
    as violin plots, with shade of colouring
    determined by the transmission scaling dispersion ratios.

    Args:
        mob_source: The mobility approach
        mob_exp_df: The mobility exponent parameter values
        ratios: The median ratios

    Returns:
        The figure
    """
    fig, axes = subplots(3, 5, figsize=[12, 12], sharey=True)
    flat_axes = axes.ravel()

    norm = Normalize(vmin=min(ratios.values()), vmax=max(ratios.values()))
    cmap = get_cmap(
        MOB_SOURCE_COLOURS[mob_source].replace("dark", "").replace("lime", "").capitalize() + "s"
    )
    palette = {c: cmap(norm(v)) for c, v in ratios.items()}

    grouping = get_avail_groupings(mob_exp_df.columns)
    for r, (region, countries) in enumerate(grouping.items()):
        ax = flat_axes[r]
        ax.set_title(region)
        plot_df = mob_exp_df[countries]
        plot_df.columns = plot_df.columns.map(get_country_short_name)
        sns.violinplot(plot_df, ax=ax, palette=palette)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=90)

    ax = flat_axes[r + 1]
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, location="left")
    ax.remove()

    for a in range(r + 1, len(flat_axes)):
        ax = flat_axes[a]
        ax.set_axis_off()

    fig.tight_layout()
    plt.close()
    return fig


def plot_composite_calibrations(
    analysis_paths: Dict[str, Dict[str, Path]],
    iso3: str,
    analyses: List[str],
    spaghs: Dict[str, pd.DataFrame],
    targets: Dict[str, pd.Series],
) -> plt.figure:
    """Plot Figure 1, combining calibration target comparisons
    with two other plotting approaches.

    Args:
        analysis_paths: The paths to the analyses
        iso3: Country identifier
        analyses: Analyses to consider
        spaghs: Spaghetti results
        targets: Calibration target data

    Returns:
        The figure
    """

    c_paths = analysis_paths[iso3]
    fig = plt.figure(figsize=[180 * MM, 100 * MM])
    gs = GridSpec(5, 6, hspace=0.2, wspace=0.15)
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.sans-serif"] = ["Arial"]

    # Calibration comparison
    msg = ".*axis already has a converter set*"
    warnings.filterwarnings("ignore", message=msg)
    ordered_analyses = [a for a in ANALYSIS_TYPES if a in spaghs]
    ordered_targets = [t for t in TARGET_TYPES if t in targets]
    for a, analysis in enumerate(ordered_analyses):
        a_spaghs = spaghs[analysis]
        for o, out in enumerate(ordered_targets):
            ax = fig.add_subplot(gs[o, a])
            a_spaghs[out].plot(ax=ax, legend=False, color="black", linewidth=0.5, alpha=0.1)
            target = targets[out]
            ax.plot(target.index, target, linewidth=0.0, marker=".", markersize=1.0)
            if o == 0:
                ax.set_title(MOB_SOURCE_ABBREVS[analysis], fontsize=7)
            if a == 0:
                ax.set_ylabel(TARGET_TYPES[out], fontsize=5)
            ymax = ax.get_ylim()[1]
            targ_max = max(targets[out]) * 1.5
            if ymax > targ_max and out != "seropos" and "prop_" not in out:
                ylim = min([ymax, targ_max])
                ax.set_ylim(-ylim * 0.05, ylim)
            ax.set_yticks([])
            if o < 4:
                ax.set_xticklabels([])
            else:
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=70, fontsize=5)
    fig.tight_layout()

    # Residual transmission scaling with credible intervals
    c_procs = [pd.read_hdf(path / "spaghetti.h5")["process"] for path in c_paths.values()]
    procs = pd.concat(c_procs, keys=analyses, axis=1)

    ax = fig.add_subplot(gs[0:2, 4:6])
    ax.set_title("residual transmission scaling", fontsize=7)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelrotation=70)
    for a in analyses:
        colour = MOB_SOURCE_COLOURS[a]
        label = MOB_SOURCE_ABBREVS[a]
        quants = procs[a].quantile([0.025, 0.5, 0.975], axis=1).T
        ax.plot(quants.index, quants[0.5], color=colour, label=label, linewidth=1.0)
        ax.fill_between(quants.index, quants[0.025], quants[0.975], alpha=0.1, color=colour)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=70, fontsize=5)

    # Residual transmission scaling dispersion posteriors
    param_posts = get_param_vals_by_analysis("dispersion_proc", analysis_paths[iso3])

    ax = fig.add_subplot(gs[3:5, 4:6])
    colours = [MOB_SOURCE_COLOURS[a] for a in param_posts.columns]
    param_posts = param_posts.rename(columns=MOB_SOURCE_ABBREVS)

    sns.kdeplot(param_posts, fill=True, ax=ax, palette=colours, alpha=0.1, linewidth=1.0)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_title("dispersion posterior distributions", fontsize=7)
    plt.setp(ax.xaxis.get_majorticklabels(), fontsize=5)
    plt.setp(ax.get_legend().get_texts(), fontsize=7)

    legend = ax.get_legend()
    legend.set_bbox_to_anchor((1.02, 0.98))
    for handle in legend.legend_handles:
        handle.set_height(5)
    for text in legend.get_texts():
        text.set_fontsize(5)

    plt.close()
    return fig


def add_cont_to_world_geodf(
    world: GeoDataFrame,
):
    """Add a column to a GeoPandas dataframe
    to indicate the continent of the country as a string.

    Args:
        world: The GeoPandas dataframe
    """
    for iso3 in world["ISO_A3"]:
        try:
            iso2 = iso3_to_iso2(iso3)
            if iso2 is None:
                raise LookupError
            cont = pc.convert_country_alpha2_to_continent_code.country_alpha2_to_continent_code(
                iso2
            )
            cont_name = pc.convert_continent_code_to_continent_name(cont)
            world.loc[world["ISO_A3"] == iso3, "continent"] = cont_name
        except KeyError:
            world.loc[world["ISO_A3"] == iso3, "continent"] = "none"
        except LookupError:
            world.loc[world["ISO_A3"] == iso3, "continent"] = "none"


def plot_waning_quant_comparison(
    quant_df: pd.DataFrame,
) -> plt.figure:
    """Plot the quantile-quantile plot for the dataframe
    created by get_quantmedian_df.

    Args:
        quant_df: The data

    Returns:
        The figure
    """
    ax = sns.kdeplot(quant_df, fill=True, linewidth=1.0, common_norm=False)
    ax.set_ylabel("")
    ax.set_xlim([0.0, 1.0])
    ax.set_yticks([])
    ax.axvline(0.5, color="dimgrey", linestyle="--")
    return ax


def plot_analysis_specific_post(
    job_path: Path,
    countries: List[str],
    analysis_type: str,
    param_name: str,
    n_cols: int,
) -> plt.figure:
    """Plot the posterior distribution of a specific parameter
    over several countries. Because there is a separate function
    for plotting all the posteriors for parameters that are common
    between analysis types, this is intended for parameters that
    are specific to a particular analysis type.

    Args:
        job_path: Path for the runs
        countries: Requested countries to plot
        analysis_type: The analysis identifier
        param_name: The parameter identifier
        n_cols: Number of columns for plot

    Returns:
        The figure
    """
    n_rows = int(np.ceil(len(countries) / n_cols))
    height = min(2.0 + n_rows * 2.0, 13.0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=[12, height])
    flat_axes = axes.ravel()
    for c, iso3 in enumerate(countries):
        cgrt_path = job_path / iso3 / analysis_type
        idata = az.from_netcdf(cgrt_path / "idata_filtered.nc")
        ax = flat_axes[c]
        az.plot_density(idata, ax=ax, hdi_prob=0.99, var_names=param_name, shade=0.2)
        ax.set_title(get_country_name(iso3))
        ax.set_xlim(0.0, 1.0)
        ax.tick_params(axis="x", labelsize=10)
    for a in range(c + 1, len(flat_axes)):
        flat_axes[a].set_axis_off()
    fig.tight_layout()
    return fig


def plot_param_post_comparison(
    countries: List[str],
    analysis_paths: Dict[str, Dict[str, Path]],
    param: str,
    req_analyses: List[str]=ANALYSIS_TYPES,
) -> plt.figure:
    """Plot posterior comparisons by country
    for a requested parameter.
    Analyses whose posterior does not contain
    the parameter are omitted, including
    no_scaling and oxcgrt_independent when
    plotting scale_exp.

    Args:
        countries: The country identifiers
        analysis_paths: The path locations
        param: The parameter name

    Returns:
        The figure
    """
    n_cols = 4
    n_rows = int(np.ceil(len(countries) / n_cols))
    height = min(2.0 + n_rows * 2.0, 13.0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=[12, height], sharex=True)
    flat_axes = axes.ravel()
    for c, iso3 in enumerate(countries):
        a_paths = analysis_paths[iso3]
        ax = flat_axes[c]
        for a, a_path in a_paths.items():
            if a in req_analyses:
                idata = az.from_netcdf(a_path / "idata_filtered.nc")
                if param not in idata.posterior:
                    continue
                colour = MOB_SOURCE_COLOURS[a]
                az.plot_density(idata, ax=ax, hdi_prob=0.99, var_names=param, shade=0.2, colors=colour)
        ax.set_title(get_country_name(iso3))
    for c in range(c + 1, len(flat_axes)):
        flat_axes[c].set_axis_off()
    fig.tight_layout()
    plt.close()
    return fig


def plot_param_map(world, param_name, upper_val, excluded=None, title="") -> plt.figure:
    """Choropleth of a country-level parameter.

    Args:
        world: GeoDataFrame with param_name column
        param_name: Column to map
        upper_val: Colour-scale upper bound
        excluded: Optional geometries to cover (solid light grey)
        title: Axes title
    """
    plt.style.use("default")
    mpl.rcParams["hatch.color"] = "lightgrey"
    fig, ax = plt.subplots(1, 1, figsize=(20, 10))
    world.boundary.plot(ax=ax, color="k", linewidth=0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    missing = world[world[param_name].isna()]
    cax = make_axes_locatable(ax).append_axes("right", size=0.4, pad=0.25)
    world.plot(
        ax=ax,
        column=param_name,
        cmap="Blues",
        legend=True,
        vmin=0,
        vmax=upper_val,
        legend_kwds={"cax": cax},
    )
    missing.plot(ax=ax, facecolor="white", edgecolor="none", hatch="//")
    ax.set_title(title, fontsize=22.0)
    if excluded is not None:
        excluded.plot(ax=ax, facecolor="lightgrey")
    plt.close()
    return fig


def plot_scale_exp_map(
    world,
    param_name,
    upper_val,
    evidence,
    title="",
    cmap="Greys",
    evidence_cmap="Reds",
) -> plt.figure:
    """Choropleth of a country-level quantity with a second colour scale
    for countries with dispersion support.

    Args:
        world: GeoDataFrame with param_name column
        param_name: Column to map
        upper_val: Colour-scale upper bound
        evidence: Subset of world with dispersion support
        title: Axes title
        cmap: Colour map for countries without support
        evidence_cmap: Colour map for the evidence subset
    """
    plt.style.use("default")
    mpl.rcParams["hatch.color"] = "lightgrey"
    fig, ax = plt.subplots(1, 1, figsize=(20, 10))
    world.boundary.plot(ax=ax, color="k", linewidth=0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    missing = world[world[param_name].isna()]
    plot_kw = dict(column=param_name, legend=False, vmin=0, vmax=upper_val)
    world.plot(ax=ax, cmap=cmap, **plot_kw)
    evidence.plot(ax=ax, cmap=evidence_cmap, **plot_kw)
    missing.plot(ax=ax, facecolor="white", edgecolor="none", hatch="//")
    ax.set_title(title, fontsize=22.0)
    divider = make_axes_locatable(ax)

    cax = divider.append_axes("right", size=0.35, pad=0.15)
    fig.colorbar(ScalarMappable(norm=Normalize(vmin=0, vmax=upper_val), cmap=evidence_cmap), cax=cax)
    cax.set_yticks([])

    cax_no_improve = divider.append_axes("right", size=0.35, pad=0.15)
    fig.colorbar(ScalarMappable(norm=Normalize(vmin=0, vmax=upper_val), cmap=cmap), cax=cax_no_improve)
    
    plt.close()
    return fig


def plot_scale_strength_figure(
    world,
    strengths: Dict[str, float],
    prop_better: Dict[str, float],
    upper_val: float = 1.0,
    support_threshold: float = 0.5,
    gdp_year: int = 2020,
    cmap: str = "Greys",
    evidence_cmap: str = "Reds",
) -> plt.figure:
    """Choropleth of composite scaling strength with GDP scatter panel.

    Layout mirrors ``plot_dispersion_evidence_figure``: world map on the left
    (red where dispersion improved relative to no scaling, grey otherwise)
    and a right-hand scatter of posterior-median strength ($1-f^{m}$) against
    GDP per capita, styled like ``plot_policy_mobility_strength_scatter``.

    Args:
        world: GeoDataFrame used for country boundaries (strength column optional)
        strengths: ISO3 to posterior-median composite scaling strength
        prop_better: ISO3 to P(dispersion improved vs baseline)
        upper_val: Colour-scale upper bound for the map and scatter y-axis
        support_threshold: ``prop_better`` cutoff for red vs grey / marker size
        gdp_year: World Bank GDP-per-capita year for the scatter x-axis
        cmap: Colour map for countries without dispersion support
        evidence_cmap: Colour map for countries with dispersion support

    Returns:
        The composed figure
    """
    plt.style.use("default")
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.sans-serif"] = ["Arial"]
    mpl.rcParams["hatch.color"] = "lightgrey"

    map_df = world.copy()
    map_df["strength"] = map_df["ISO_A3"].map(strengths)
    supported_iso3 = {i for i, p in prop_better.items() if p > support_threshold}
    evidence = map_df[map_df["ISO_A3"].isin(supported_iso3)]
    missing = map_df[map_df["strength"].isna()]
    plot_kw = dict(column="strength", legend=False, vmin=0, vmax=upper_val)

    gdps = get_gdps(gdp_year)
    panel = pd.DataFrame(
        {
            "strength": strengths,
            "prop_better": prop_better,
            "continent": {iso3: get_cont_of_country(iso3) for iso3 in strengths},
            "gdp": {iso3: gdps.get(wb_iso3(iso3), np.nan) for iso3 in strengths},
        }
    ).dropna(subset=["strength", "gdp"])
    panel = panel.loc[panel["gdp"] > 0]

    fig_w, fig_h = 270 * MM, 100 * MM
    fig = plt.figure(figsize=[fig_w, fig_h])
    map_left, map_bottom, map_height = 0.04, 0.2, 0.78
    map_width = map_height * (fig_h / fig_w) * 2.05
    cbar_left = map_left + map_width + 0.008
    cbar_width = 0.012
    cbar_gap = 0.006
    panel_left = cbar_left + 2 * cbar_width + cbar_gap + 0.05
    panel_width = 0.97 - panel_left

    map_ax = fig.add_axes([map_left, map_bottom, map_width, map_height])
    cax_yes = fig.add_axes([cbar_left, map_bottom, cbar_width, map_height])
    cax_no = fig.add_axes(
        [cbar_left + cbar_width + cbar_gap, map_bottom, cbar_width, map_height]
    )
    panel_ax = fig.add_axes([panel_left, map_bottom, panel_width, map_height])

    map_df.plot(ax=map_ax, cmap=cmap, **plot_kw)
    evidence.plot(ax=map_ax, cmap=evidence_cmap, **plot_kw)
    missing.plot(ax=map_ax, facecolor="white", edgecolor="none", hatch="//")
    map_df.boundary.plot(ax=map_ax, color="k", linewidth=0.25)
    map_ax.set_aspect("equal", adjustable="box")
    map_ax.set_xticks([])
    map_ax.set_yticks([])
    for spine in map_ax.spines.values():
        spine.set_visible(False)

    fig.canvas.draw()
    map_pos = map_ax.get_position()
    cax_yes.set_position([cbar_left, map_pos.y0, cbar_width, map_pos.height])
    cax_no.set_position(
        [cbar_left + cbar_width + cbar_gap, map_pos.y0, cbar_width, map_pos.height]
    )
    panel_ax.set_position([panel_left, map_pos.y0, panel_width, map_pos.height])

    yes_bar = fig.colorbar(
        ScalarMappable(norm=Normalize(vmin=0, vmax=upper_val), cmap=evidence_cmap),
        cax=cax_yes,
    )
    no_bar = fig.colorbar(
        ScalarMappable(norm=Normalize(vmin=0, vmax=upper_val), cmap=cmap),
        cax=cax_no,
    )
    yes_bar.ax.tick_params(labelsize=6, length=0, labelleft=False, labelright=False)
    no_bar.ax.tick_params(labelsize=6)
    cax_yes.set_ylabel("")
    cax_no.set_ylabel(r"$1-f^{m}$", fontsize=7)

    supported_mask = panel["prop_better"] > support_threshold
    for cont, colour in CONT_CMAP.items():
        cont_mask = panel["continent"] == cont
        if not cont_mask.any():
            continue
        cont_label = pc.convert_continent_code_to_continent_name(cont)
        supported = panel.loc[cont_mask & supported_mask]
        panel_ax.scatter(
            supported["gdp"],
            supported["strength"],
            color=colour,
            edgecolors="k",
            s=45,
            label=cont_label,
            alpha=0.8,
            zorder=3,
        )
        unsupported = panel.loc[cont_mask & ~supported_mask]
        panel_ax.scatter(
            unsupported["gdp"],
            unsupported["strength"],
            color=colour,
            edgecolors="k",
            s=8,
            marker="s",
            alpha=0.8,
            zorder=2,
        )

    # Regression line
    log_gdp = np.log10(panel["gdp"].to_numpy(dtype=float))
    strength = panel["strength"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(log_gdp, strength, 1)
    x_line = np.linspace(log_gdp.min(), log_gdp.max(), 80)
    panel_ax.plot(
        10**x_line,
        slope * x_line + intercept,
        color="0.35",
        linestyle=":",
        linewidth=0.9,
        zorder=1,
    )

    # Spearman statistic
    rho, _ = spearmanr(panel["gdp"], panel["strength"])
    panel_ax.text(
        0.95,
        0.05,
        f"Spearman $\\rho$ = {rho:.2f}",
        transform=panel_ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
    )

    panel_ax.set_xscale("log")
    panel_ax.set_xlim(panel["gdp"].min() / 1.3, panel["gdp"].max() * 1.3)
    panel_ax.set_ylim(0.0, 1.0)
    panel_ax.set_yticklabels([])
    print(f"GDP per capita ({gdp_year}, US$)")
    panel_ax.set_xlabel("GDP", fontsize=7)
    panel_ax.tick_params(labelsize=6)
    panel_ax.spines["top"].set_visible(False)
    panel_ax.spines["right"].set_visible(False)

    cont_handles = [
        Patch(facecolor=colour, edgecolor="k", label=pc.convert_continent_code_to_continent_name(cont))
        for cont, colour in CONT_CMAP.items()
        if (panel["continent"] == cont).any()
    ]
    fig.legend(
        handles=cont_handles,
        loc="lower center",
        ncol=min(3, len(cont_handles)),
        frameon=False,
        fontsize=6,
        bbox_to_anchor=(panel_left + panel_width / 2.0, 0.01),
    )

    plt.close()
    return fig


def plot_best_policy(world, missing, exclude
) -> plt.figure:
    plt.style.use("default")
    mpl.rcParams["hatch.color"] = "lightgrey"
    policy_codes = OXCGRT_COLMAP["custom"]
    fig, ax = plt.subplots(1, 1, figsize=(20, 10))
    world.boundary.plot(ax=ax, color="k", linewidth=0.4)
    ax.set_xticks([])
    ax.set_yticks([])

    cmap = mcolors.ListedColormap([OXCGRT_LOCATION_CMAP[p] for p in policy_codes])
    avail = world[world["best_policy"].notna()]
    avail.plot(ax=ax, column="best_name", categorical=True, categories=policy_codes, cmap=cmap, edgecolor="none")
    missing.plot(ax=ax, facecolor="white", edgecolor="none", hatch="//")
    if exclude is not None:
        exclude.plot(ax=ax, facecolor="lightgrey")

    handles = [Patch(facecolor=OXCGRT_LOCATION_CMAP[p], label=OXCGRT_LOCS[p]) for p in policy_codes]
    ax.legend(handles=handles, loc="lower left", fontsize=16)


def plot_policy_weight_heatmap(
    summary: pd.DataFrame,
    countries: List[str],
    max_dev: float = 2.5,
    row_height: float = 0.19,
) -> plt.figure:
    """Country by policy matrix of boundary-mass log-odds B,
    with composite scaling strength in a final column.

    Colour is centred at zero (the Uniform[0, 1] prior value of B)
    on a fixed symmetric scale of +/- max_dev, so continent panels
    remain comparable as countries are added or removed.

    Args:
        summary: Output of get_policy_weight_summary
        countries: Country identifiers, in the order to be plotted
        max_dev: Symmetrical colour-scale limit for the B panel
        row_height: Vertical space allowed for each country

    Returns:
        The figure
    """
    plt.style.use("default")
    policies = OXCGRT_COLMAP["custom"]
    data = summary.loc[countries]
    tilts = data[policies].to_numpy(dtype=float)

    fig, (ax, sax) = plt.subplots(
        1,
        2,
        figsize=(7.5, 2.8 + row_height * len(countries)),
        sharey=True,
        layout="constrained",
        gridspec_kw={"width_ratios": [len(policies), 1.0]},
    )
    weight_img = ax.imshow(tilts, cmap="RdBu_r", vmin=-max_dev, vmax=max_dev, aspect="auto")
    strength_img = sax.imshow(data[["strength"]].to_numpy(dtype=float), cmap="Reds", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_yticks(range(len(countries)), [get_country_short_name(i) for i in countries])
    ax.tick_params(labelsize=7)
    for panel, labels in ((ax, [OXCGRT_LOCS[p] for p in policies]), (sax, ["strength"])):
        panel.xaxis.set_ticks_position("top")
        panel.set_xticks(range(len(labels)), labels, rotation=55.0, ha="left", fontsize=7)
        panel.set_xticks(np.arange(len(labels) + 1) - 0.5, minor=True)
        panel.set_yticks(np.arange(len(countries) + 1) - 0.5, minor=True)
        panel.grid(which="minor", color="white", linewidth=0.5)
        panel.tick_params(which="minor", length=0)

    for img, panel, label, aspect in (
        (weight_img, ax, r"$B=\log\!\left[P(\omega>0.9)/P(\omega<0.1)\right]$", 45),
        (strength_img, sax, "$1-f^{m}$", 5),
    ):
        bar = fig.colorbar(img, ax=panel, location="bottom", aspect=aspect, pad=0.01)
        bar.set_label(label, fontsize=8)
        bar.ax.tick_params(labelsize=7)

    plt.close()
    return fig


def plot_effect_scatter(
    metrics: pd.DataFrame,
) -> plt.figure:
    """Side-by-side scatter of range and IQR policy-effect metrics
    across OxCGRT floored and independent analyses.

    Args:
        metrics: Output of get_all_policy_effect_metrics

    Returns:
        The figure
    """
    panel_titles = {"range": "range", "iqr": "interquartile range"}
    fig, axes = plt.subplots(1, 2, figsize=[12, 6])
    for ax, metric in zip(axes, ["range", "iqr"]):
        xcol, ycol = f"floored_{metric}", f"indep_{metric}"
        for cont, colour in CONT_CMAP.items():
            mask = metrics["continent"] == cont
            if not mask.any():
                continue
            ax.scatter(
                metrics.loc[mask, xcol],
                metrics.loc[mask, ycol],
                color=colour,
                label=pc.convert_continent_code_to_continent_name(cont),
                edgecolors="k",
                linewidths=0.3,
                s=18,
            )
        rho, _ = spearmanr(metrics[xcol], metrics[ycol])
        lim = max(metrics[xcol].max(), metrics[ycol].max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", alpha=0.4, linewidth=0.8)
        ax.set_xlim(0, metrics[xcol].max() * 1.05)
        ax.set_ylim(0, metrics[ycol].max() * 1.05)
        # ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("OxCGRT floored")
        ax.set_ylabel("OxCGRT independent")
        ax.set_title(panel_titles[metric])
        ax.text(
            0.95,
            0.05,
            f"Spearman $\\rho$ = {rho:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
        )
        plt.close()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    return fig


def plot_policy_mobility_strength_scatter(
    summary: pd.DataFrame,
    mob_analyses: List[str] = ("g_mob", "fb_visited_mob"),
) -> plt.figure:
    """Scatter policy vs mobility composite scaling strength.

    One panel per mobility analysis. Points are coloured by continent
    (CONT_CMAP). All dual-coverage countries are shown.

    Args:
        summary: Country-indexed frame with columns strength_policy,
            prop_better_policy, continent, and strength_<mob> per panel
        mob_analyses: Mobility analysis types to plot as panels

    Returns:
        The figure
    """
    n_panels = len(mob_analyses)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=[135 * MM * n_panels, 170 * MM],
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)

    # No mobility analyses for Oceania
    cont_cmap = {k: v for k, v in CONT_CMAP.items() if k != "OC"}

    for i, (ax, mob) in enumerate(zip(axes, mob_analyses)):
        ycol = f"strength_{mob}"
        panel = summary.dropna(subset=["strength_policy", ycol]).copy()
        for cont, colour in cont_cmap.items():
            cont_mask = panel["continent"] == cont
            supported_mask = panel["prop_better_policy"] > 0.5
            cont_label = pc.convert_continent_code_to_continent_name(cont)

            supported = panel.loc[cont_mask & supported_mask]
            ax.scatter(
                supported["strength_policy"],
                supported[ycol],
                color=colour,
                edgecolors="k",
                s=80,
                label=cont_label,
                alpha=0.8,
            )

            unsupported = panel.loc[cont_mask & ~supported_mask]
            ax.scatter(
                unsupported["strength_policy"],
                unsupported[ycol],
                color=colour,
                edgecolors="k",
                s=14,
                marker="s",
                alpha=0.8,
            )

        ax.plot([0.0, 1.0], [0, 1.0], color="0.5", linestyle="--")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"OxCGRT floored strength ($1-f^{m}$)", fontsize=12)
        if i == 0:
            ax.set_ylabel(r"Mobility strength ($1-f^{m}$)", fontsize=12)
        ax.set_title(ANALYSIS_NAMES[mob], fontsize=14)
        ax.tick_params(labelsize=10)
        rho, _ = spearmanr(panel["strength_policy"], panel[ycol])
        txt = f"Spearman $\\rho$ = {rho:.2f}"
        ax.text(0.95, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=11)

    cont_handles = []
    for cont, colour in cont_cmap.items():
        cont_name = pc.convert_continent_code_to_continent_name(cont)
        patch = Patch(facecolor=colour, edgecolor="k", label=cont_name)
        cont_handles.append(patch)

    fig.legend(handles=cont_handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.subplots_adjust(wspace=0.08)
    plt.close()
    return fig


def plot_policy_mobility_floor_pairs(
    summary: pd.DataFrame,
    mob_analyses: List[str] = ("g_mob", "fb_visited_mob"),
) -> plt.figure:
    """Paired floor comparison of OxCGRT floored versus mobility.

    Countries sit on the horizontal axis in continent blocks, then sorted
    by policy floor) Vertical connectors join each country's policy and
    mobility floor parameter marker. Each panel keeps only countries for which
    there is evidence of an effect for both OxCGRT floored and the respective
    mobility analysis (as determined by whether the proportion of 
    dispersion parameter estimates is greater than 0.5).

    Args:
        summary: Country-indexed frame with floor_policy, continent,
            prop_better_policy, floor_<mob>, and prop_better_<mob> columns
        mob_analyses: Mobility analysis types to plot as rows

    Returns:
        The figure
    """
    plt.style.use("default")

    n_panels = len(mob_analyses)
    # Match landscape manuscript width used by Figure 4 (~270 mm).
    fig, axes = plt.subplots(n_panels, 1, figsize=[270 * MM, 82 * MM * n_panels], sharex=False)
    axes = np.atleast_1d(axes)

    for i_panel, (ax, mob) in enumerate(zip(axes, mob_analyses)):

        # Data plotting
        ycol = f"floor_{mob}"
        pb_col = f"prop_better_{mob}"
        panel = summary.dropna(subset=["floor_policy", ycol, pb_col]).copy()
        prop_better_mask = (panel["prop_better_policy"] >= 0.5) & (panel[pb_col] >= 0.5)
        panel = panel.loc[prop_better_mask]
        cont_rank = {c: i for i, c in enumerate(CONT_CMAP)}
        panel = panel.assign(_cont_rank=panel["continent"].map(cont_rank))
        panel = panel.sort_values(["_cont_rank", "floor_policy"])
        xs = np.arange(len(panel))
        for x, (iso3, row) in zip(xs, panel.iterrows()):
            colour = CONT_CMAP.get(row["continent"], "0.4")
            ax.plot([x, x], [row["floor_policy"], row[ycol]], color="0.75", linewidth=0.9, zorder=1)
            ax.scatter(x, row["floor_policy"], marker="s", s=28, facecolors=colour, edgecolors="k", linewidths=0.9, zorder=2)
            ax.scatter(x, row[ycol], marker="o", s=30, facecolors=colour, edgecolors="k", linewidths=0.9, zorder=2)

        # Continent separators and labels
        boundaries = []
        for cont in CONT_CMAP:
            idx = np.where(panel["continent"].to_numpy() == cont)[0]
            if len(idx) == 0:
                continue
            boundaries.append((cont, idx[0], idx[-1]))
            if idx[0] > 0:
                ax.axvline(idx[0] - 0.5, color="0.85", linewidth=1.0, zorder=0)
        for cont, left, right in boundaries:
            cont_name = pc.convert_continent_code_to_continent_name(cont)
            if i_panel == len(axes) - 1 and cont == "SA":
                cont_name = "S. America"
            trans = ax.get_xaxis_transform()
            ax.text((left + right) / 2, 1.02, cont_name, transform=trans, ha="center", va="bottom", fontsize=9, clip_on=False)

        # Cosmetics
        ax.set_xlim(-0.5, len(panel) - 0.5)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("floor", fontsize=10)
        ax.set_title(f"OxCGRT floored vs {ANALYSIS_NAMES[mob]}", fontsize=12, pad=16)
        ax.set_xticks(xs)
        ax.set_xticklabels([get_country_short_name(i) for i in panel.index], rotation=90, fontsize=7)
        ax.tick_params(axis="y", labelsize=9)

    # Legend on first panel only
    pol_handle = plt.Line2D([0], [0], marker="s", color="k", linestyle="None", markersize=7, label="OxCGRT floored")
    mob_handle = plt.Line2D([0], [0], marker="o", color="k", linestyle="None", markersize=7, label="mobility")
    shape_handles = [pol_handle, mob_handle]
    axes[0].legend(handles=shape_handles, loc="upper right", fontsize=8, frameon=False)

    fig.tight_layout()
    plt.close()
    return fig
