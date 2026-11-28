//
//  TrueOversampleCore.cs
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Runtime.CompilerServices;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace TrueOversample;

public sealed class TrueOversampleCore : INotifyPropertyChanged
{
    private const string ModeDefaultLabel = "Default (Ultra precision, GPU, NTT)";
    private const string ModeCompatibleLabel = "Compatible (Ultra precision, CPU, NTT)";
    private const string ModeConventionalLabel = "Conventional (High precision, GPU, Multiply-Accumulate)";

    public event PropertyChangedEventHandler? PropertyChanged;

    private readonly DispatcherQueue _dispatcher;
    private CancellationTokenSource? _cts;

    public ObservableCollection<AudioFileItem> FileItems { get; } = new();

    public int[] TapOptions { get; } = { 16385, 32769, 65537, 131073, 262145, 524289, 1048577, 2097153 };
    public int[] SegmentSizeOptions { get; } = { 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 };

    public ObservableCollection<string> ProcessingModeOptions { get; } = new()
    {
        ModeDefaultLabel,
        ModeCompatibleLabel,
        ModeConventionalLabel
    };

    private string? _outputDirectoryPath;
    public string? OutputDirectoryPath
    {
        get => _outputDirectoryPath;
        set
        {
            if (_outputDirectoryPath != value)
            {
                _outputDirectoryPath = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(HasOutputDirectory));
                OnPropertyChanged(nameof(OutputDirectoryDisplay));
                OnPropertyChanged(nameof(OutputDirectoryToolTip));
            }
        }
    }

    public bool HasOutputDirectory => !string.IsNullOrWhiteSpace(_outputDirectoryPath);
    public string OutputDirectoryDisplay => HasOutputDirectory
        ? (Path.GetFileName(_outputDirectoryPath!.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)) is { Length: > 0 } name ? name : _outputDirectoryPath!)
        : AppLocalization.Get("OutputDirNotSelected");
    public string OutputDirectoryToolTip => _outputDirectoryPath ?? AppLocalization.Get("OutputDirNotSelectedToolTip");

    private int _selectedTapCountIndex = 2; // 65537 (2^16 + 1)
    public int SelectedTapCountIndex
    {
        get => _selectedTapCountIndex;
        set
        {
            if (value < 0 || value >= TapOptions.Length) return;
            if (_selectedTapCountIndex != value) { _selectedTapCountIndex = value; OnPropertyChanged(); }
        }
    }

    private int _selectedWindowTypeIndex = 0; // Hann window (default)
    public int SelectedWindowTypeIndex
    {
        get => _selectedWindowTypeIndex;
        set
        {
            if (value < 0) return;
            if (_selectedWindowTypeIndex != value) { _selectedWindowTypeIndex = value; OnPropertyChanged(); }
        }
    }

    private int _selectedOutputFormatIndex = 0; // 32bit Int
    public int SelectedOutputFormatIndex
    {
        get => _selectedOutputFormatIndex;
        set
        {
            if (value < 0) return;
            if (_selectedOutputFormatIndex != value) { _selectedOutputFormatIndex = value; OnPropertyChanged(); }
        }
    }

    private string _gpuInfoRaw = "";
    private string _cpuInfoRaw = "";

    private int _selectedPrecisionModeIndex = 0; // 0 = Default (GPU NTT), 1 = Compatible (CPU NTT), 2 = Conventional (GPU MAC)
    public int SelectedPrecisionModeIndex
    {
        get => _selectedPrecisionModeIndex;
        set
        {
            if (value < 0) return;
            int effective = (RequiresNttMode && value == (int)ToePrecisionMode.Conventional)
                ? (_isGpuAvailable ? (int)ToePrecisionMode.Default : (int)ToePrecisionMode.Compatible)
                : value;
            if (_selectedPrecisionModeIndex != effective)
            {
                _selectedPrecisionModeIndex = effective;
                OnPropertyChanged();
                OnPropertyChanged(nameof(UsesNttMode));
                OnPropertyChanged(nameof(IsSegmentSizeEnabled));
                OnPropertyChanged(nameof(SegmentRowOpacity));
                UpdateDeviceInfoBadge();
            }
            else if (effective != value)
            {
                OnPropertyChanged();
            }
        }
    }

    private int _selectedSegmentSizeIndex = 6; // 1024
    public int SelectedSegmentSizeIndex
    {
        get => _selectedSegmentSizeIndex;
        set
        {
            if (value < 0 || value >= SegmentSizeOptions.Length) return;
            if (_selectedSegmentSizeIndex != value) { _selectedSegmentSizeIndex = value; OnPropertyChanged(); }
        }
    }

    private bool _useAdjacentTrackPadding;
    public bool UseAdjacentTrackPadding
    {
        get => _useAdjacentTrackPadding;
        set
        {
            bool effective = IsGaplessDisabled ? false : value;
            if (_useAdjacentTrackPadding != effective)
            {
                _useAdjacentTrackPadding = effective;
                OnPropertyChanged();
                RefreshFileItemMetadata();
            }
            else if (effective != value)
            {
                OnPropertyChanged();
            }
        }
    }

    private double _progress;
    public double Progress
    {
        get => _progress;
        set
        {
            if (Math.Abs(_progress - value) > 0.0005)
            {
                _progress = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(ProgressPercent));
                OnPropertyChanged(nameof(ProgressPercentText));
            }
        }
    }

    public double ProgressPercent => Math.Clamp(_progress * 100.0, 0.0, 100.0);
    public string ProgressPercentText => $"{(int)Math.Clamp(_progress * 100.0, 0.0, 100.0)}%";

    private string _speedMessage = "";
    public string SpeedMessage
    {
        get => _speedMessage;
        set
        {
            if (_speedMessage != value)
            {
                _speedMessage = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(SpeedVisibility));
            }
        }
    }

    public Visibility SpeedVisibility => string.IsNullOrEmpty(_speedMessage) ? Visibility.Collapsed : Visibility.Visible;

    private Func<string> _statusMessageProvider = () => AppLocalization.Get("DropOrSelectPrompt");
    private string _statusMessage = AppLocalization.Get("DropOrSelectPrompt");
    public string StatusMessage
    {
        get => _statusMessage;
        set { if (_statusMessage != value) { _statusMessage = value; OnPropertyChanged(); } }
    }

    private void SetStatusMessage(Func<string> provider)
    {
        _statusMessageProvider = provider;
        StatusMessage = provider();
    }

    private string _gpuInfoText = AppLocalization.Get("CheckingCudaGpu");
    public string GpuInfoText
    {
        get => _gpuInfoText;
        set { if (_gpuInfoText != value) { _gpuInfoText = value; OnPropertyChanged(); } }
    }

    private bool _isGpuAvailable;
    public bool IsGpuAvailable
    {
        get => _isGpuAvailable;
        set { if (_isGpuAvailable != value) { _isGpuAvailable = value; OnPropertyChanged(); } }
    }

    private bool _isProcessing;
    public bool IsProcessing
    {
        get => _isProcessing;
        set
        {
            if (_isProcessing != value)
            {
                _isProcessing = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(IsNotProcessing));
                OnPropertyChanged(nameof(IsGaplessEnabled));
                OnPropertyChanged(nameof(IsSegmentSizeEnabled));
                OnPropertyChanged(nameof(SegmentRowOpacity));
                OnPropertyChanged(nameof(CanStart));
                OnPropertyChanged(nameof(StartButtonTitle));
                OnPropertyChanged(nameof(ProcessingInfoVisibility));
                OnPropertyChanged(nameof(CancelButtonVisibility));
                RefreshFileItemMetadata();
            }
        }
    }

    private static readonly SolidColorBrush GaplessNormalBrush = new(Color.FromArgb(180, 140, 140, 150));
    private static readonly SolidColorBrush GaplessWarningBrush = new(Color.FromArgb(255, 243, 156, 18));

    public bool RequiresNttMode => FileItems.Any(x => x.RequiresNtt);
    public bool UsesNttMode => _selectedPrecisionModeIndex == (int)ToePrecisionMode.Default
        || _selectedPrecisionModeIndex == (int)ToePrecisionMode.Compatible;
    public bool HasMixedSampleRates => FileItems.Where(x => x.SampleRate.HasValue).Select(x => x.SampleRate!.Value).Distinct().Count() > 1;
    public bool HasMixedBitDepths => FileItems.Where(x => !string.IsNullOrEmpty(x.BitDepthLabel)).Select(x => x.BitDepthLabel).Distinct().Count() > 1;
    public bool IsGaplessDisabled => HasMixedSampleRates || HasMixedBitDepths;

    public bool IsNotProcessing => !_isProcessing;
    public Visibility NttNoticeVisibility => RequiresNttMode ? Visibility.Visible : Visibility.Collapsed;
    public string NttNoticeText => AppLocalization.Get("NttRestrictedNotice");
    public bool IsGaplessEnabled => !_isProcessing && !IsGaplessDisabled;
    public string GaplessSubtitleText => (HasMixedSampleRates, HasMixedBitDepths) switch
    {
        (true, true) => AppLocalization.Get("GaplessDisabledBoth"),
        (true, false) => AppLocalization.Get("GaplessDisabledSampleRate"),
        (false, true) => AppLocalization.Get("GaplessDisabledBitDepth"),
        _ => AppLocalization.Get("GaplessSubtitleDefault")
    };
    public Brush GaplessSubtitleBrush => IsGaplessDisabled ? GaplessWarningBrush : GaplessNormalBrush;

    public bool IsSegmentSizeEnabled => !_isProcessing && !UsesNttMode;
    public double SegmentRowOpacity => UsesNttMode ? 0.45 : 1.0;
    public bool CanStart => !_isProcessing && FileItems.Count > 0;
    public Visibility EmptyStateVisibility => FileItems.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
    public Visibility FileListVisibility => FileItems.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    public Visibility SortButtonVisibility => FileItems.Count > 1 ? Visibility.Visible : Visibility.Collapsed;
    public Visibility ProcessingInfoVisibility => _isProcessing ? Visibility.Visible : Visibility.Collapsed;
    public Visibility CancelButtonVisibility => _isProcessing ? Visibility.Visible : Visibility.Collapsed;
    public string FileListHeaderText => AppLocalization.Format("TargetFilesHeaderFormat", FileItems.Count);

    public string StartButtonTitle
    {
        get
        {
            if (_isProcessing) return AppLocalization.Get("ProcessingButton");
            if (FileItems.Count > 1) return AppLocalization.Format("StartOversamplingMultipleFormat", FileItems.Count);
            return AppLocalization.Get("StartOversamplingSingle");
        }
    }

    public TrueOversampleCore(DispatcherQueue dispatcher)
    {
        _dispatcher = dispatcher;
        var (ok, gpuInfo) = NativeEngine.GetGpuInfo();
        var (_, cpuInfo) = NativeEngine.GetCpuInfo();
        IsGpuAvailable = ok;
        _gpuInfoRaw = gpuInfo;
        _cpuInfoRaw = cpuInfo;

        // Default to GPU (CUDA) NTT when available; automatically fall back to Compatible (CPU NTT) otherwise
        _selectedPrecisionModeIndex = ok ? (int)ToePrecisionMode.Default : (int)ToePrecisionMode.Compatible;
        UpdateDeviceInfoBadge();

        AppLocalization.Instance.LanguageChanged += RefreshLocalizedMessages;
    }

    public void RefreshLocalizedMessages()
    {
        var (ok, gpuInfo) = NativeEngine.GetGpuInfo();
        IsGpuAvailable = ok;
        _gpuInfoRaw = gpuInfo;
        UpdateDeviceInfoBadge();

        StatusMessage = _statusMessageProvider();
        OnPropertyChanged(nameof(OutputDirectoryDisplay));
        OnPropertyChanged(nameof(OutputDirectoryToolTip));
        OnPropertyChanged(nameof(NttNoticeText));
        OnPropertyChanged(nameof(GaplessSubtitleText));
        OnPropertyChanged(nameof(FileListHeaderText));
        OnPropertyChanged(nameof(StartButtonTitle));

        foreach (var item in FileItems)
        {
            item.RefreshLocalization();
        }
    }

    private void UpdateDeviceInfoBadge()
    {
        if (_selectedPrecisionModeIndex == (int)ToePrecisionMode.Compatible)
        {
            GpuInfoText = $"CPU: {_cpuInfoRaw}";
        }
        else
        {
            GpuInfoText = _isGpuAvailable ? $"CUDA: {_gpuInfoRaw}" : _gpuInfoRaw;
        }
    }

    public void AddPaths(IEnumerable<string> paths)
    {
        if (IsProcessing) return;

        var existing = new HashSet<string>(
            FileItems.Select(x => Path.GetFullPath(x.FilePath)),
            StringComparer.OrdinalIgnoreCase);

        int addedCount = 0;
        int duplicateCount = 0;
        int skippedCount = 0;

        void TryAddFile(string filePath)
        {
            if (!string.Equals(Path.GetExtension(filePath), ".wav", StringComparison.OrdinalIgnoreCase))
            {
                skippedCount++;
                return;
            }
            string full = Path.GetFullPath(filePath);
            if (!existing.Add(full))
            {
                duplicateCount++;
                return;
            }
            var (sr, bits, isFloat) = NativeEngine.ProbeWavFormat(full);
            FileItems.Add(new AudioFileItem(full, sr, bits, isFloat));
            addedCount++;
        }

        foreach (var rawPath in paths)
        {
            if (string.IsNullOrWhiteSpace(rawPath)) continue;
            if (Directory.Exists(rawPath))
            {
                try
                {
                    var wavs = Directory.EnumerateFiles(rawPath, "*", SearchOption.AllDirectories)
                        .Where(f => string.Equals(Path.GetExtension(f), ".wav", StringComparison.OrdinalIgnoreCase))
                        .ToList();
                    wavs.Sort(NativeEngine.StrCmpLogicalW);
                    if (wavs.Count == 0)
                    {
                        skippedCount++;
                    }
                    else
                    {
                        foreach (var w in wavs) TryAddFile(w);
                    }
                }
                catch
                {
                    skippedCount++;
                }
            }
            else if (File.Exists(rawPath))
            {
                TryAddFile(rawPath);
            }
            else
            {
                skippedCount++;
            }
        }

        RefreshFileListBindings();

        if (addedCount > 0)
        {
            int finalAdded = addedCount;
            int totalCount = FileItems.Count;
            int finalSkipped = skippedCount;
            SetStatusMessage(() =>
            {
                string msg = AppLocalization.Format("AddedFilesFormat", finalAdded, totalCount);
                if (finalSkipped > 0) msg += AppLocalization.Format("SkippedNonWavFormat", finalSkipped);
                return msg;
            });
        }
        else if (duplicateCount > 0)
        {
            SetStatusMessage(() => AppLocalization.Get("FilesAlreadyInList"));
        }
        else if (skippedCount > 0)
        {
            SetStatusMessage(() => AppLocalization.Get("ErrorOnlyWavAllowed"));
        }
    }

    public void RemoveFile(AudioFileItem item)
    {
        if (IsProcessing) return;
        FileItems.Remove(item);
        RefreshFileListBindings();
        if (FileItems.Count == 0)
        {
            SetStatusMessage(() => AppLocalization.Get("DropOrSelectPrompt"));
        }
        else
        {
            int count = FileItems.Count;
            SetStatusMessage(() => AppLocalization.Format("TargetFilesStatusFormat", count));
        }
    }

    public void MoveFile(AudioFileItem item, int offset)
    {
        if (IsProcessing) return;
        int idx = FileItems.IndexOf(item);
        int target = idx + offset;
        if (idx < 0 || target < 0 || target >= FileItems.Count) return;
        FileItems.Move(idx, target);
        RefreshFileItemMetadata();
    }

    public void SortFilesByName()
    {
        if (IsProcessing || FileItems.Count <= 1) return;
        var sorted = FileItems.ToList();
        sorted.Sort((a, b) => NativeEngine.StrCmpLogicalW(a.FileName, b.FileName));
        FileItems.Clear();
        foreach (var item in sorted) FileItems.Add(item);
        RefreshFileItemMetadata();
    }

    public void ClearFiles()
    {
        if (IsProcessing) return;
        FileItems.Clear();
        Progress = 0.0;
        SpeedMessage = "";
        RefreshFileListBindings();
        SetStatusMessage(() => AppLocalization.Get("DropOrSelectPrompt"));
    }

    public void CancelOversampling()
    {
        _cts?.Cancel();
        SetStatusMessage(() => AppLocalization.Get("StoppingProcessing"));
    }

    public async Task StartOversamplingAsync(Func<Task<string?>> pickOutputFolderAsync)
    {
        if (IsProcessing) return;
        if (FileItems.Count == 0)
        {
            SetStatusMessage(() => AppLocalization.Get("ErrorNoFilesSelected"));
            return;
        }

        if (!HasOutputDirectory)
        {
            var picked = await pickOutputFolderAsync();
            if (string.IsNullOrWhiteSpace(picked))
            {
                SetStatusMessage(() => AppLocalization.Get("OutputFolderSelectionCancelled"));
                return;
            }
            OutputDirectoryPath = picked;
        }

        string outDir = OutputDirectoryPath!;
        foreach (var item in FileItems)
        {
            item.State = ToeFileState.Pending;
            item.Progress = 0.0;
            item.Detail = "";
        }

        EnforceConstraintsIfNeeded();

        var inputPaths = FileItems.Select(x => x.FilePath).ToList();
        int effectivePrecisionMode = (RequiresNttMode && SelectedPrecisionModeIndex == (int)ToePrecisionMode.Conventional)
            ? (_isGpuAvailable ? (int)ToePrecisionMode.Default : (int)ToePrecisionMode.Compatible)
            : SelectedPrecisionModeIndex;
        bool effectiveGapless = !IsGaplessDisabled && UseAdjacentTrackPadding;
        var options = new ToeBatchOptions
        {
            TapCount = TapOptions[SelectedTapCountIndex],
            SegmentSize = SegmentSizeOptions[SelectedSegmentSizeIndex],
            IsFloatOutput = SelectedOutputFormatIndex == 1 ? 1 : 0,
            PrecisionMode = effectivePrecisionMode,
            UseAdjacentTrackPadding = effectiveGapless ? 1 : 0,
            WindowType = SelectedWindowTypeIndex
        };

        IsProcessing = true;
        Progress = 0.0;
        SpeedMessage = "";
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;

        try
        {
            var (rc, summary) = await Task.Run(() =>
            {
                NativeEngine.ToeStatusCallback onStatus = (msg, speed, overall, _) =>
                {
                    _dispatcher.TryEnqueue(() =>
                    {
                        if (!string.IsNullOrEmpty(msg))
                        {
                            string captured = msg;
                            SetStatusMessage(() => captured);
                        }
                        SpeedMessage = speed ?? "";
                        Progress = Math.Clamp(overall, 0.0, 1.0);
                    });
                };

                NativeEngine.ToeFileStatusCallback onFile = (fileIndex, state, fileProg, detail, _) =>
                {
                    _dispatcher.TryEnqueue(() =>
                    {
                        if (fileIndex >= 0 && fileIndex < FileItems.Count)
                        {
                            var it = FileItems[fileIndex];
                            it.State = (ToeFileState)state;
                            it.Progress = fileProg;
                            if (!string.IsNullOrEmpty(detail)) it.Detail = detail;
                        }
                    });
                };

                return NativeEngine.ProcessBatch(inputPaths, outDir, options, onStatus, onFile, ct);
            });

            if (string.IsNullOrWhiteSpace(summary))
            {
                int finalRc = rc;
                SetStatusMessage(() => finalRc == 0
                    ? AppLocalization.Get("DoneFallback")
                    : AppLocalization.Get("ProcessingFinishedFallback"));
            }
            else
            {
                string finalSummary = summary;
                SetStatusMessage(() => finalSummary);
            }

            if (rc == 0)
            {
                Progress = 1.0;
            }
            else if (rc < 0)
            {
                Progress = 0.0;
            }
        }
        catch (Exception ex)
        {
            string errMsg = ex.Message;
            SetStatusMessage(() => AppLocalization.Format("ErrorOccurredFormat", errMsg));
            Progress = 0.0;
        }
        finally
        {
            SpeedMessage = "";
            _cts?.Dispose();
            _cts = null;
            IsProcessing = false;
        }
    }

    private void SyncProcessingModeOptions()
    {
        bool needsNtt = RequiresNttMode;
        if (needsNtt)
        {
            if (_selectedPrecisionModeIndex == (int)ToePrecisionMode.Conventional)
            {
                SelectedPrecisionModeIndex = _isGpuAvailable
                    ? (int)ToePrecisionMode.Default
                    : (int)ToePrecisionMode.Compatible;
            }
            if (ProcessingModeOptions.Count > 2)
            {
                ProcessingModeOptions.RemoveAt(2);
            }
        }
        else
        {
            if (ProcessingModeOptions.Count == 2)
            {
                ProcessingModeOptions.Add(ModeConventionalLabel);
            }
        }
    }

    private void EnforceConstraintsIfNeeded()
    {
        SyncProcessingModeOptions();
        if (IsGaplessDisabled && _useAdjacentTrackPadding)
        {
            UseAdjacentTrackPadding = false;
        }
    }

    private void RefreshFileListBindings()
    {
        EnforceConstraintsIfNeeded();
        RefreshFileItemMetadata();
        OnPropertyChanged(nameof(EmptyStateVisibility));
        OnPropertyChanged(nameof(FileListVisibility));
        OnPropertyChanged(nameof(SortButtonVisibility));
        OnPropertyChanged(nameof(FileListHeaderText));
        OnPropertyChanged(nameof(CanStart));
        OnPropertyChanged(nameof(StartButtonTitle));
        OnPropertyChanged(nameof(RequiresNttMode));
        OnPropertyChanged(nameof(NttNoticeVisibility));
        OnPropertyChanged(nameof(NttNoticeText));
        OnPropertyChanged(nameof(HasMixedSampleRates));
        OnPropertyChanged(nameof(HasMixedBitDepths));
        OnPropertyChanged(nameof(IsGaplessDisabled));
        OnPropertyChanged(nameof(IsGaplessEnabled));
        OnPropertyChanged(nameof(GaplessSubtitleText));
        OnPropertyChanged(nameof(GaplessSubtitleBrush));
    }

    private void RefreshFileItemMetadata()
    {
        bool multi = FileItems.Count > 1;
        bool mixedRates = HasMixedSampleRates;
        for (int i = 0; i < FileItems.Count; i++)
        {
            var item = FileItems[i];
            item.Index = i;
            item.ShowMultiControls = multi;
            item.HasMixedSampleRates = mixedRates;
            item.IsGaplessHighlighted = UseAdjacentTrackPadding;
            item.IsEditingAllowed = !IsProcessing;
            item.CanMoveUp = !IsProcessing && i > 0;
            item.CanMoveDown = !IsProcessing && i < FileItems.Count - 1;
        }
    }

    private void OnPropertyChanged([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
}
