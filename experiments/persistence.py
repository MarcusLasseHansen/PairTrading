from dataclasses import replace

import numpy as np
from modules.cointegration import calc_coint, significant_pairs
from modules.find_pairs import find_pairs


def run(settings, close_data_raw, open_data_raw, dollar_volume_data):
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index
    window = settings.pair_find_period

    print("Note: Testing Engle-Granger cointegration persistence on liquid pairs only (no FDR).")
    coint_settings = replace(
        settings,
        coint=True,
        fdr_method="OFF",
        io_filter=False,
        near_size_filter=False,
        hl_filter=False,
        halflife_time_stoploss=False,
        freeze_at_trade=False,
        ret_corr=False,
        px_corr=False,
        hurst_filter=False,
        hedge_ratio_stability_filter=False,
        pair_ranking="ssd",
        max_find_pairs=999999,
    )
    liq_settings = replace(coint_settings, coint=False)

    cointed_pairs = 0
    still_cointed = 0
    non_cointed_pairs = 0
    recointed_pairs = 0

    for split_indx in range(settings.start_time, len(dates) - window, settings.retest_time):
        win_close = close_data[split_indx - window:split_indx]
        win_raw = close_data_raw[split_indx - window:split_indx]
        win_vol = dollar_volume_data.iloc[split_indx - window:split_indx]
        fwd_close = close_data[split_indx:split_indx + window]

        coint_pairs = list(find_pairs(win_close, win_raw, win_vol, coint_settings, None, None, None))
        still_coint_pairs = significant_pairs(
            calc_coint(fwd_close, coint_settings.coint_method, coint_settings.johan_coint_alpha, coint_pairs, settings.num_threads),
            coint_settings,
        )

        all_liquid_pairs = list(find_pairs(win_close, win_raw, win_vol, liq_settings, None, None, None))
        coint_set = set(coint_pairs)
        non_coint_pairs = [pair for pair in all_liquid_pairs if pair not in coint_set]
        new_coint_pairs = significant_pairs(
            calc_coint(fwd_close, coint_settings.coint_method, coint_settings.johan_coint_alpha, non_coint_pairs, settings.num_threads),
            coint_settings,
        )

        cointed_pairs += len(coint_pairs)
        still_cointed += len(still_coint_pairs)
        non_cointed_pairs += len(non_coint_pairs)
        recointed_pairs += len(new_coint_pairs)

    print("Cointed/Total: ", cointed_pairs / (cointed_pairs + non_cointed_pairs))
    print("Still Cointed/Cointed: ", still_cointed / cointed_pairs if cointed_pairs else np.nan)
    print("Recointed/non_cointed: ", recointed_pairs / non_cointed_pairs if non_cointed_pairs else np.nan)
