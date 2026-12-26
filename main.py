import argparse

from experiments import backtest, compare, filter_data, grid_search, persistence, hedge_ratio_test
from modules.data import download_benchmarks, download_data, download_rates, get_data
from settings import PRESETS, make_settings

# To add an experiment add it here and add a .py file with a run function in the experiments folder
EXPERIMENTS = {
    "backtest": backtest.run,
    "compare": compare.run,
    "grid_search": grid_search.run,
    "persistence": persistence.run,
    "filter_data": filter_data.run,
    "hedge_ratio_test": hedge_ratio_test.run,
}

def main():
    parser = argparse.ArgumentParser(description="Pairs Trading")
    parser.add_argument("--preset", choices=PRESETS, default="baseline")
    parser.add_argument("--data", help="folder with the data files, usually already defined by the preset")
    parser.add_argument("--experiment", choices=EXPERIMENTS, help="override the preset's experiment")
    args = parser.parse_args()
    overrides = {}
    if args.data:
        overrides["data_dir"] = args.data
    if args.experiment:
        overrides["experiment"] = args.experiment
    settings = make_settings(args.preset, **overrides)

    download_data(settings)
    download_rates(settings)
    download_benchmarks(settings)
    EXPERIMENTS[settings.experiment](settings, *get_data(settings))

if __name__ == "__main__":
    main()
