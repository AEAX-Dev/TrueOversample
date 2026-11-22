//
//  App.xaml.cs
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

using System.Globalization;
using System.Resources;
using Microsoft.UI.Xaml;

namespace TrueOversample;

public static class AppLocalization
{
    private static readonly ResourceManager Manager =
        new("TrueOversample.Strings.Resources", typeof(AppLocalization).Assembly);

    public static string Get(string key) =>
        Manager.GetString(key, CultureInfo.CurrentUICulture) ?? key;

    public static string Format(string key, params object[] args) =>
        string.Format(CultureInfo.CurrentCulture, Get(key), args);

    // XAML static bindings
    public static string DropWavHint => Get(nameof(DropWavHint));
    public static string SelectFiles => Get(nameof(SelectFiles));
    public static string SortByName => Get(nameof(SortByName));
    public static string SortByNameToolTip => Get(nameof(SortByNameToolTip));
    public static string Add => Get(nameof(Add));
    public static string Clear => Get(nameof(Clear));
    public static string MoveUp => Get(nameof(MoveUp));
    public static string MoveDown => Get(nameof(MoveDown));
    public static string RemoveFromList => Get(nameof(RemoveFromList));
    public static string OutputFolderLabel => Get(nameof(OutputFolderLabel));
    public static string Choose => Get(nameof(Choose));
    public static string FilterTapsLabel => Get(nameof(FilterTapsLabel));
    public static string WindowFunctionLabel => Get(nameof(WindowFunctionLabel));
    public static string WindowFunctionToolTip => Get(nameof(WindowFunctionToolTip));
    public static string WindowHannDefault => Get(nameof(WindowHannDefault));
    public static string WindowKaiser15 => Get(nameof(WindowKaiser15));
    public static string WindowKaiser18 => Get(nameof(WindowKaiser18));
    public static string WindowKaiser22 => Get(nameof(WindowKaiser22));
    public static string OutputFormatLabel => Get(nameof(OutputFormatLabel));
    public static string OutputFormatInt32Default => Get(nameof(OutputFormatInt32Default));
    public static string OutputFormatFloat32 => Get(nameof(OutputFormatFloat32));
    public static string PrecisionSpeedLabel => Get(nameof(PrecisionSpeedLabel));
    public static string NttLockedNotice => Get(nameof(NttLockedNotice));
    public static string DirectSumCountLabel => Get(nameof(DirectSumCountLabel));
    public static string Segment16 => Get(nameof(Segment16));
    public static string Segment32 => Get(nameof(Segment32));
    public static string Segment64 => Get(nameof(Segment64));
    public static string Segment128 => Get(nameof(Segment128));
    public static string Segment256 => Get(nameof(Segment256));
    public static string Segment512 => Get(nameof(Segment512));
    public static string Segment1024 => Get(nameof(Segment1024));
    public static string Segment2048 => Get(nameof(Segment2048));
    public static string Segment4096 => Get(nameof(Segment4096));
    public static string GaplessLabel => Get(nameof(GaplessLabel));
    public static string GaplessToolTip => Get(nameof(GaplessToolTip));
    public static string Cancel => Get(nameof(Cancel));
}

public partial class App : Application
{
    private Window? _window;

    public App()
    {
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        _window = new MainWindow();
        _window.Activate();
    }
}
