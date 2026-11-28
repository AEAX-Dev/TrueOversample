//
//  AudioFileItem.cs
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

using System.ComponentModel;
using System.Runtime.CompilerServices;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace TrueOversample;

public sealed class AudioFileItem : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;

    public string FilePath { get; }
    public string FileName { get; }
    public int? SampleRate { get; }
    public int? BitDepth { get; }
    public bool IsFloatPcm { get; }

    public bool RequiresNtt => IsFloatPcm || (BitDepth ?? 0) > 16;

    public string SampleRateLabel => SampleRate.HasValue ? FormatSampleRate(SampleRate.Value) : "";
    public Visibility SampleRateBadgeVisibility => SampleRate.HasValue ? Visibility.Visible : Visibility.Collapsed;
    public string SampleRateToolTip => SampleRate.HasValue
        ? AppLocalization.Format("SampleRateToolTipFormat", FormatSampleRate(SampleRate.Value), FormatSampleRate(SampleRate.Value * 8))
        : "";

    public string BitDepthLabel => BitDepth.HasValue
        ? (IsFloatPcm ? $"{BitDepth.Value}bit Float" : $"{BitDepth.Value}bit")
        : "";
    public Visibility BitDepthBadgeVisibility => BitDepth.HasValue ? Visibility.Visible : Visibility.Collapsed;

    private bool _hasMixedSampleRates;
    public bool HasMixedSampleRates
    {
        get => _hasMixedSampleRates;
        set
        {
            if (_hasMixedSampleRates != value)
            {
                _hasMixedSampleRates = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(SampleRateForeground));
                OnPropertyChanged(nameof(SampleRateBackground));
            }
        }
    }

    public static string FormatSampleRate(int rate)
    {
        if (rate % 1000 == 0) return $"{rate / 1000}kHz";
        if (rate % 100 == 0) return $"{rate / 1000.0:F1}kHz";
        if (rate % 10 == 0) return $"{rate / 1000.0:F2}kHz";
        if (rate >= 1000) return $"{rate / 1000.0:F3}kHz";
        return $"{rate}Hz";
    }

    private int _index;
    public int Index
    {
        get => _index;
        set
        {
            if (_index != value)
            {
                _index = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(IndexDisplay));
            }
        }
    }

    public string IndexDisplay => $"{_index + 1}";

    private bool _showMultiControls;
    public bool ShowMultiControls
    {
        get => _showMultiControls;
        set
        {
            if (_showMultiControls != value)
            {
                _showMultiControls = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(IndexVisibility));
                OnPropertyChanged(nameof(ReorderVisibility));
            }
        }
    }

    private bool _isGaplessHighlighted;
    public bool IsGaplessHighlighted
    {
        get => _isGaplessHighlighted;
        set
        {
            if (_isGaplessHighlighted != value)
            {
                _isGaplessHighlighted = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(IndexBrush));
            }
        }
    }

    private bool _isEditingAllowed = true;
    public bool IsEditingAllowed
    {
        get => _isEditingAllowed;
        set
        {
            if (_isEditingAllowed != value)
            {
                _isEditingAllowed = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(EditControlsVisibility));
                OnPropertyChanged(nameof(ReorderVisibility));
            }
        }
    }

    private bool _canMoveUp;
    public bool CanMoveUp
    {
        get => _canMoveUp;
        set { if (_canMoveUp != value) { _canMoveUp = value; OnPropertyChanged(); } }
    }

    private bool _canMoveDown;
    public bool CanMoveDown
    {
        get => _canMoveDown;
        set { if (_canMoveDown != value) { _canMoveDown = value; OnPropertyChanged(); } }
    }

    private ToeFileState _state = ToeFileState.Pending;
    public ToeFileState State
    {
        get => _state;
        set
        {
            if (_state != value)
            {
                _state = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(IsPendingVisibility));
                OnPropertyChanged(nameof(IsProcessingVisibility));
                OnPropertyChanged(nameof(IsCompletedVisibility));
                OnPropertyChanged(nameof(IsCancelledVisibility));
                OnPropertyChanged(nameof(IsFailedVisibility));
                OnPropertyChanged(nameof(StatusText));
                OnPropertyChanged(nameof(StatusBrush));
                OnPropertyChanged(nameof(RowBackground));
            }
        }
    }

    private double _progress;
    public double Progress
    {
        get => _progress;
        set
        {
            if (Math.Abs(_progress - value) > 0.001)
            {
                _progress = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(StatusText));
            }
        }
    }

    private string _detail = "";
    public string Detail
    {
        get => _detail;
        set
        {
            if (_detail != value)
            {
                _detail = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(StatusToolTip));
            }
        }
    }

    public Visibility IndexVisibility => _showMultiControls ? Visibility.Visible : Visibility.Collapsed;
    public Visibility EditControlsVisibility => _isEditingAllowed ? Visibility.Visible : Visibility.Collapsed;
    public Visibility ReorderVisibility => (_isEditingAllowed && _showMultiControls) ? Visibility.Visible : Visibility.Collapsed;

    public Visibility IsPendingVisibility => _state == ToeFileState.Pending ? Visibility.Visible : Visibility.Collapsed;
    public Visibility IsProcessingVisibility => _state == ToeFileState.Processing ? Visibility.Visible : Visibility.Collapsed;
    public Visibility IsCompletedVisibility => _state == ToeFileState.Completed ? Visibility.Visible : Visibility.Collapsed;
    public Visibility IsCancelledVisibility => _state == ToeFileState.Cancelled ? Visibility.Visible : Visibility.Collapsed;
    public Visibility IsFailedVisibility => _state == ToeFileState.Failed ? Visibility.Visible : Visibility.Collapsed;

    public string StatusText => _state switch
    {
        ToeFileState.Processing => $"{(int)(_progress * 100)}%",
        ToeFileState.Completed => AppLocalization.Get("StatusDone"),
        ToeFileState.Cancelled => AppLocalization.Get("StatusCancelled"),
        ToeFileState.Failed => AppLocalization.Get("StatusError"),
        _ => ""
    };

    public string StatusToolTip => _state switch
    {
        ToeFileState.Completed when !string.IsNullOrEmpty(_detail) => AppLocalization.Format("SavedFileToolTipFormat", _detail),
        ToeFileState.Cancelled => AppLocalization.Get("ProcessingCancelled"),
        ToeFileState.Failed when !string.IsNullOrEmpty(_detail) => _detail,
        _ => FilePath
    };

    private static readonly SolidColorBrush CyanBrush = new(Color.FromArgb(255, 0, 188, 212));
    private static readonly SolidColorBrush GreenBrush = new(Color.FromArgb(255, 46, 204, 113));
    private static readonly SolidColorBrush OrangeBrush = new(Color.FromArgb(255, 243, 156, 18));
    private static readonly SolidColorBrush RedBrush = new(Color.FromArgb(255, 231, 76, 60));
    private static readonly SolidColorBrush SecondaryBrush = new(Color.FromArgb(180, 140, 140, 150));
    private static readonly SolidColorBrush SubtleBadgeBgBrush = new(Color.FromArgb(22, 128, 128, 128));
    private static readonly SolidColorBrush CyanBadgeBgBrush = new(Color.FromArgb(38, 0, 188, 212));
    private static readonly SolidColorBrush OrangeBadgeBgBrush = new(Color.FromArgb(38, 243, 156, 18));
    private static readonly SolidColorBrush NormalRowBrush = new(Color.FromArgb(14, 128, 128, 128));
    private static readonly SolidColorBrush ActiveRowBrush = new(Color.FromArgb(36, 0, 188, 212));

    public Brush IndexBrush => _isGaplessHighlighted ? CyanBrush : SecondaryBrush;
    public Brush RowBackground => _state == ToeFileState.Processing ? ActiveRowBrush : NormalRowBrush;
    public Brush StatusBrush => _state switch
    {
        ToeFileState.Processing => CyanBrush,
        ToeFileState.Completed => GreenBrush,
        ToeFileState.Cancelled => OrangeBrush,
        ToeFileState.Failed => RedBrush,
        _ => SecondaryBrush
    };
    public Brush SampleRateForeground => _hasMixedSampleRates ? OrangeBrush : SecondaryBrush;
    public Brush SampleRateBackground => _hasMixedSampleRates ? OrangeBadgeBgBrush : SubtleBadgeBgBrush;
    public Brush BitDepthForeground => RequiresNtt ? CyanBrush : SecondaryBrush;
    public Brush BitDepthBackground => RequiresNtt ? CyanBadgeBgBrush : SubtleBadgeBgBrush;

    public AudioFileItem(string path, int? sampleRate = null, int? bitDepth = null, bool isFloatPcm = false)
    {
        FilePath = path;
        FileName = Path.GetFileName(path);
        SampleRate = sampleRate;
        BitDepth = bitDepth;
        IsFloatPcm = isFloatPcm;
    }

    public void RefreshLocalization()
    {
        OnPropertyChanged(nameof(SampleRateToolTip));
        OnPropertyChanged(nameof(StatusText));
        OnPropertyChanged(nameof(StatusToolTip));
    }

    private void OnPropertyChanged([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
}
