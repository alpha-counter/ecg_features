import os
import wfdb
import neurokit2 as nk
import numpy as np
import matplotlib.pyplot as plt

db_name = 'qtdb'
ROOT_DB_DIR = os.path.expanduser('./wfdb_databases')


def list_qt_records(root_dir=ROOT_DB_DIR):
    """
    Return a sorted list of QT record names in ROOT_DB_DIR/qtdb.
    """
    records = []
    base_dir = os.path.join(root_dir, db_name)
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(
            f"Database folder not found at {base_dir}. Please ensure the QT Database is downloaded correctly."
        )
    for fname in os.listdir(base_dir):
        if fname.endswith('.hea'):
            records.append(os.path.splitext(fname)[0])
    return sorted(records)


def preprocess_record(record_name, root_dir=ROOT_DB_DIR, fs=250):
    """
    Load a QT record from ROOT_DB_DIR/qtdb, clean, delineate, and extract QT intervals (ms).
    """
    base_dir = os.path.join(root_dir, db_name)
    record_path = os.path.join(base_dir, record_name)
    rec = wfdb.rdrecord(record_path)
    ecg = rec.p_signal[:, 0]
    # Lead II is the most stable in this dataset, so I stick to the first column here

    ecg_cleaned = nk.ecg_clean(ecg, sampling_rate=fs)

    signals, rpeaks_info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
    rpeaks = np.array(rpeaks_info.get('ECG_R_Peaks', []), dtype=int)
    if len(rpeaks) == 0:
        return []

    delineated, waves = nk.ecg_delineate(ecg_cleaned, rpeaks, sampling_rate=fs, method='dwt')

    def get_indices(container, possible_keys):
        # NeuroKit occasionally renames columns, so I just walk the aliases I care about
        arr = None
        if isinstance(container, dict):
            for key in possible_keys:
                if key in container:
                    arr = np.array(container[key])
                    break
        else:
            for key in possible_keys:
                if key in container.columns:
                    arr = container[key].values
                    break
        return arr if arr is not None else np.array([])

    q_onsets = get_indices(waves, ['ECG_Q_Onsets', 'ECG_R_Onsets', 'ECG_QRS_Onsets'])
    t_offsets = get_indices(waves, ['ECG_T_Offsets', 'ECG_T_Offsets'])

    n = min(len(q_onsets), len(t_offsets))
    q_on = q_onsets[:n]
    t_off = t_offsets[:n]

    mask = (~np.isnan(q_on)) & (~np.isnan(t_off)) & (t_off > q_on)
    # Drop anything with inverted or missing delineations before converting to ms
    qt_intervals = ((t_off[mask] - q_on[mask]) / fs * 1000).tolist()

    return qt_intervals


def visualize_intervals(intervals, record_name=None):
    """
    Plot a histogram of QT intervals for a given record.
    """
    plt.figure()
    if intervals:
        plt.hist(intervals, bins=30)
    else:
        plt.text(0.5, 0.5, 'No valid QT intervals', ha='center', va='center')
    title = "QT Interval Distribution"
    if record_name:
        title += f" for {record_name}"
    plt.title(title)
    plt.xlabel("QT Interval (ms)")
    plt.ylabel("Count")
    plt.show()


def visualize_signal(record_name, root_dir=ROOT_DB_DIR, fs=250):
    """
    Plot ECG with annotations for a given record.
    """
    base_dir = os.path.join(root_dir, db_name)
    record_path = os.path.join(base_dir, record_name)
    rec = wfdb.rdrecord(record_path)
    ecg = rec.p_signal[:, 0]

    ecg_cleaned = nk.ecg_clean(ecg, sampling_rate=fs)
    signals, rpeaks_info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
    rpeaks = np.array(rpeaks_info.get('ECG_R_Peaks', []), dtype=int)

    delineated, waves = nk.ecg_delineate(ecg_cleaned, rpeaks, sampling_rate=fs, method='dwt')

    def get_indices(container, possible_keys):
        arr = None
        if isinstance(container, dict):
            for key in possible_keys:
                if key in container:
                    arr = np.array(container[key])
                    break
        else:
            for key in possible_keys:
                if key in container.columns:
                    arr = container[key].values
                    break
        return arr if arr is not None else np.array([])

    q_onsets = get_indices(waves, ['ECG_Q_Onsets', 'ECG_R_Onsets', 'ECG_QRS_Onsets'])
    t_offsets = get_indices(waves, ['ECG_T_Offsets'])

    rpeaks_idx = rpeaks
    q_on_idx = q_onsets[np.isfinite(q_onsets)].astype(int)
    t_off_idx = t_offsets[np.isfinite(t_offsets)].astype(int)

    times = np.arange(len(ecg_cleaned)) / fs
    plt.figure(figsize=(12, 4))
    plt.plot(times, ecg_cleaned, label='ECG (cleaned)')
    if rpeaks_idx.size > 0:
        plt.scatter(rpeaks_idx/fs, ecg_cleaned[rpeaks_idx], marker='x', label='R-peaks')
    if q_on_idx.size > 0:
        plt.scatter(q_on_idx/fs, ecg_cleaned[q_on_idx], marker='o', label='Q onsets')
    if t_off_idx.size > 0:
        plt.scatter(t_off_idx/fs, ecg_cleaned[t_off_idx], marker='o', label='T offsets')
    plt.title(f"ECG Delineation for {record_name}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.show()

if __name__ == '__main__':
    records = list_qt_records()[:5]
    for rec in records:
        intervals = preprocess_record(rec)
        print(f"{rec}: {len(intervals)} QT intervals extracted")
        visualize_intervals(intervals, rec)
        visualize_signal(rec)
