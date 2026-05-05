import pandas as pd #עבודה עם טבלאות (DataFrame)
import numpy as np #חישובים
import matplotlib.pyplot as plt #גרפים
from neo.io import BlackrockIO #קריאה של נתוני EEG/Neurophysiology
import mne  # עיבוד אותות נוירולוגיים, סינון ועוד
from scipy.stats import spearmanr #קורלציה ספירמן
from statsmodels.stats.multitest import multipletests  # תיקון ערכי p בריבוי בדיקות סטטיסטיות.

csv_file = r"C:\Users\giler\OneDrive\שולחן העבודה\אופיר - עבודות\אלפא\D59\03_Encoding_Rambam_2024-12-12_11h26.07.749.csv"
df = pd.read_csv(csv_file) #שומר קובץ לתוך דאטא פריים

df['EncodingSentences'] = df['EncodingSentences'].str.strip()
df = df.dropna(subset=['EncodingSentences']).reset_index(drop=True) #מסיר שורות ריקות

sentence_list = [
    -1.0 if 'aversive' in str(val).lower()
    else 0.0 if 'silence' in str(val).lower()
    else 0.5 if 'neutral' in str(val).lower()
    else np.nan
    for val in df['USList']
]

alpha = 0.2 # קצב למידה
V = 0.0 #הערכה נוכחית של "ערך צפוי"
PE_list = [] #ההבדל בין הערך שנצפה (V) לערך שהתקבל (lam)
V_updated = []

print("Trial | Stimulus | V_{t+1}")
print("-" * 30)

for i, lam in enumerate(sentence_list, start=1):
    PE = lam - V
    PE_list.append(PE)
    V = V + alpha * PE
    V_updated.append(V)
    print(f"{i:>5} | {df['EncodingSentences'].iloc[i-1]:<8} | {V:>7.3f}")

male_mask = df['EncodingSentences'].str.startswith('Male_voice') #בוחר רק את השורות שמתחילות ב-"Male_voice
V_male = [v for v, is_male in zip(V_updated, male_mask) if is_male]
print(V_male)
PE_male = [p for p, is_male in zip(PE_list, male_mask) if is_male]
x = list(range(1, len(PE_list) + 1))

plt.figure(figsize=(8, 4))
plt.plot(x, V_updated, marker='o', linestyle='-', color='blue')
plt.xlabel('Trial')
plt.ylabel('V (הייפיצ ךרע ) ')
plt.title('V (הייפיצ ךרע ) םייוסינה לכ ךרואל')
plt.xticks(x)
plt.grid(True)
plt.yticks(np.arange(min(V_updated), max(V_updated) + 0.1, 0.1))
plt.show()


# --- התחלה של ניתוח RMS והגדרת stimuli ---
nev_file = r"C:\Users\giler\OneDrive\שולחן העבודה\אופיר - עבודות\אלפא\D59\20241212-112758-001.nev"
reader = BlackrockIO(nev_file)
block_nev = reader.read_block()

# רשימת המספרים של הגירויים של Male_voice מתוך עמודת count, מותאם ל-NEV (מ-0)
male_sentences = df[df['EncodingSentences'].str.startswith('Male_voice')]
male_stim_numbers = (male_sentences['count'] - 1).tolist()
male_stim_count_map = dict(zip(male_stim_numbers, male_sentences['count']))

stimuli = []
stim_duration = 1.5  # שניות
stim_count = 0

for seg in block_nev.segments:
    for ev in seg.events:
        for label, t in zip(ev.labels, ev.times):
            try:
                if isinstance(label, bytes):
                    val = label[0]
                else:
                    val = int(label)
            except:
                continue

            if val == 50:
                stim_count += 1
                if stim_count in male_stim_numbers:
                    start_time = float(t)
                    end_time = start_time + stim_duration
                    csv_count = male_stim_count_map[stim_count]
                    stimuli.append((stim_count, csv_count, start_time, end_time))

# קריאה של NS5
nsx_file = r"C:\Users\giler\OneDrive\שולחן העבודה\אופיר - עבודות\אלפא\D59\20241212-112750-001.ns5"
nsx_reader = BlackrockIO(filename=nsx_file)
block_nsx = nsx_reader.read_block(lazy=True)
analog = block_nsx.segments[0].analogsignals[0]
fs = float(analog.sampling_rate)
n_channels = analog.shape[1]
print(f"Number of channels: {n_channels}")

def read_window(signal_proxy, start_time, duration, channel):
    from quantities import s
    start_time_q = start_time * s
    end_time_q = (start_time + duration) * s
    window = signal_proxy.time_slice(start_time_q, end_time_q)
    sig = np.array(window[:, channel].magnitude, dtype=np.float32)
    sig = sig.flatten()
    return sig

def clean_signal_with_mne(signal, fs, l_freq=1, h_freq=150, notch_freq=50, clip_uV=300):
    signal = np.clip(signal, -clip_uV, clip_uV)
    info = mne.create_info(ch_names=["chan"], sfreq=fs, ch_types=["eeg"])
    raw = mne.io.RawArray(signal[np.newaxis, :], info, verbose=False)
    raw.notch_filter(freqs=[notch_freq], method='iir', verbose=False)
    raw.filter(l_freq=l_freq, h_freq=h_freq, method='iir', phase='zero', verbose=False)
    return raw.get_data()[0]

# --- חישוב RMS לכל ערוץ ---
corrs_full_window = []
pvals_full_window = []

for ch in range(n_channels):
    rms_all_trials = []
    for stim in stimuli:
        start_time = stim[2]
        start_offset = 0.2
        duration = 0.4
        sig = read_window(analog, start_time=start_time + start_offset, duration=duration, channel=ch)
        sig = clean_signal_with_mne(sig, fs)
        rms_all_trials.append(np.sqrt(np.mean(sig ** 2)))
    corr, p = spearmanr(V_male, rms_all_trials)
    corrs_full_window.append(corr)
    pvals_full_window.append(p)


ch = 0  # לדוגמה ערוץ 0

rms_trials = []

for stim in stimuli:
    start_time = stim[2]
    sig = read_window(analog, start_time=start_time + 0.2, duration=0.4, channel=ch)
    sig = clean_signal_with_mne(sig, fs)
    rms_trials.append(np.sqrt(np.mean(sig ** 2)))

plt.figure(figsize=(8,4))
plt.plot(rms_trials, marker='o')
plt.xlabel("Trial")
plt.ylabel("RMS")
#plt.title(f"RMS לכל טריאל (ערוץ {ch}) - חלון 200–600ms")
plt.title("RMS in CH 0 per trial")
plt.grid(True)
plt.show()


rej_full, pvals_full_corrected, _, _ = multipletests(pvals_full_window, alpha=0.05, method='fdr_bh')

plt.figure(figsize=(12,4))
plt.bar(range(n_channels), corrs_full_window, color='gray', alpha=0.5)
plt.bar([i for i, sig in enumerate(rej_full) if sig], [corrs_full_window[i] for i, sig in enumerate(rej_full) if sig],
        color='red', alpha=0.8)
plt.xlabel("Channel")
plt.ylabel("Spearman r")
#plt.title("Correlation RMS לכל החלון (red = significant after FDR)")
plt.title("correlation RMS - 200-600 ms (red = significant after FDR)")
plt.show()

# --- חישוב RMS לפי 4 חלונות בתוך הטריאל ---
n_subwindows = 4
subwindow_corrs = np.zeros((n_channels, n_subwindows))
subwindow_pvals = np.zeros((n_channels, n_subwindows))
subwindow_rms_all_channels = [[] for _ in range(n_channels)]

for ch in range(n_channels):
    stimulus_rms_subwindows = []
    for stim in stimuli:
        start_time = stim[2]
        start_offset = 0.2
        duration = 0.4
        sig = read_window(analog, start_time=start_time + start_offset, duration=duration, channel=ch)
        sig = clean_signal_with_mne(sig, fs)

        sub_len = len(sig) // n_subwindows
        rms_sub = []
        for i in range(n_subwindows):
            sub_sig = sig[i*sub_len:(i+1)*sub_len]
            rms_sub.append(np.sqrt(np.mean(sub_sig ** 2)))
        stimulus_rms_subwindows.append(rms_sub)

    stimulus_rms_subwindows = np.array(stimulus_rms_subwindows)
    subwindow_rms_all_channels[ch] = stimulus_rms_subwindows

    for w in range(n_subwindows):
        corr_w, p_w = spearmanr(V_male, stimulus_rms_subwindows[:, w])
        subwindow_corrs[ch, w] = corr_w
        subwindow_pvals[ch, w] = p_w

subwindow_p_corrected = np.zeros_like(subwindow_pvals)
for w in range(n_subwindows):
    rej_w, p_corr_w, _, _ = multipletests(subwindow_pvals[:, w], alpha=0.05, method='fdr_bh')
    subwindow_p_corrected[:, w] = p_corr_w


ch = 0

stimulus_rms_subwindows = np.array(subwindow_rms_all_channels[ch])

fig, axes = plt.subplots(1, 4, figsize=(20,4), sharey=True)

for w in range(4):
    axes[w].plot(stimulus_rms_subwindows[:, w], marker='o')
    axes[w].set_title(f'Window {w+1}')
    axes[w].set_xlabel('Trial')

axes[0].set_ylabel('RMS')
#plt.suptitle(f"RMS לכל טריאל לפי 4 חלונות זמן (Channel {ch})")
plt.suptitle(f"RMS for each trial - 4 windows CH 0")
plt.show()


plt.figure(figsize=(10,5))
plt.imshow(subwindow_corrs, aspect='auto', cmap='bwr', vmin=-1, vmax=1)
plt.colorbar(label='Spearman r')
plt.xlabel('Time window בתוך הטריאל')
plt.ylabel('Channel')
plt.title('Correlation RMS עם V לפי חלונות זמן')
plt.show()


# --- גרפים לפי 4 חלונות עם צבע לפי מובהקות FDR ---
fig, axes = plt.subplots(1, n_subwindows, figsize=(20,4), sharey=True)
for w in range(n_subwindows):
    colors = ['red' if subwindow_p_corrected[ch, w] < 0.05 else 'gray' for ch in range(n_channels)]
    axes[w].bar(range(n_channels), subwindow_corrs[:, w], color=colors, alpha=0.8)
    axes[w].set_xlabel(f'Window {w+1}')
    axes[w].set_xticks(range(0, n_channels, max(1, n_channels//10)))
    if w == 0:
        axes[w].set_ylabel('Spearman r')
    axes[w].set_title(f'Correlation RMS - Window {w+1}')
#plt.suptitle('Correlation RMS עם V לפי חלונות זמן (red = significant after FDR)', fontsize=16)
plt.suptitle('correlation RMS - 200-600 ms - 4 windows (red = significant after FDR)')
plt.show()
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()