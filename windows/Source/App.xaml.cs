//
//  App.xaml.cs
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

using System.ComponentModel;
using System.Globalization;
using System.Resources;
using Microsoft.UI.Xaml;

namespace TrueOversample;

public enum AppLanguage
{
    English,
    Japanese
}

public sealed class AppLocalization : INotifyPropertyChanged
{
    public static AppLocalization Instance { get; } = new();

    private static readonly ResourceManager Manager =
        new("TrueOversample.Strings.Resources", typeof(AppLocalization).Assembly);

    private static readonly string SettingsDir =
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "TrueOversample");
    private static readonly string LanguageFilePath =
        Path.Combine(SettingsDir, "language.txt");

    public event PropertyChangedEventHandler? PropertyChanged;
    public event Action? LanguageChanged;

    private AppLanguage _currentLanguage;
    private CultureInfo _culture;

    public AppLanguage CurrentLanguage
    {
        get => _currentLanguage;
        set
        {
            if (_currentLanguage == value) return;
            _currentLanguage = value;
            _culture = CultureFor(value);
            SaveLanguage(value);
            NativeEngine.SetLanguage(value);
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(string.Empty));
            LanguageChanged?.Invoke();
        }
    }

    public bool IsEnglish => _currentLanguage == AppLanguage.English;
    public bool IsJapanese => _currentLanguage == AppLanguage.Japanese;

    private AppLocalization()
    {
        _currentLanguage = ResolveInitialLanguage();
        _culture = CultureFor(_currentLanguage);
        NativeEngine.SetLanguage(_currentLanguage);
    }

    private static CultureInfo CultureFor(AppLanguage language) =>
        language == AppLanguage.Japanese ? new CultureInfo("ja") : new CultureInfo("en");

    private static AppLanguage ResolveInitialLanguage()
    {
        try
        {
            if (File.Exists(LanguageFilePath))
            {
                string saved = File.ReadAllText(LanguageFilePath).Trim().ToLowerInvariant();
                if (saved == "ja") return AppLanguage.Japanese;
                if (saved == "en") return AppLanguage.English;
            }
        }
        catch
        {
            // Fall back to system UI culture if settings file cannot be read
        }
        return CultureInfo.CurrentUICulture.TwoLetterISOLanguageName.Equals("ja", StringComparison.OrdinalIgnoreCase)
            ? AppLanguage.Japanese
            : AppLanguage.English;
    }

    private static void SaveLanguage(AppLanguage language)
    {
        try
        {
            Directory.CreateDirectory(SettingsDir);
            File.WriteAllText(LanguageFilePath, language == AppLanguage.Japanese ? "ja" : "en");
        }
        catch
        {
            // Ignore persistence errors
        }
    }

    public static string Get(string key) =>
        Manager.GetString(key, Instance._culture) ?? key;

    public static string Format(string key, params object[] args) =>
        string.Format(Instance._culture, Get(key), args);

    // XAML live-updating bindings
    public string LanguageMenuLabel => Get(nameof(LanguageMenuLabel));
    public string DropWavHint => Get(nameof(DropWavHint));
    public string SelectFiles => Get(nameof(SelectFiles));
    public string SortByName => Get(nameof(SortByName));
    public string SortByNameToolTip => Get(nameof(SortByNameToolTip));
    public string Add => Get(nameof(Add));
    public string Clear => Get(nameof(Clear));
    public string MoveUp => Get(nameof(MoveUp));
    public string MoveDown => Get(nameof(MoveDown));
    public string RemoveFromList => Get(nameof(RemoveFromList));
    public string OutputFolderLabel => Get(nameof(OutputFolderLabel));
    public string Choose => Get(nameof(Choose));
    public string FilterTapsLabel => Get(nameof(FilterTapsLabel));
    public string WindowFunctionLabel => Get(nameof(WindowFunctionLabel));
    public string WindowFunctionToolTip => Get(nameof(WindowFunctionToolTip));
    public string WindowHannDefault => Get(nameof(WindowHannDefault));
    public string WindowKaiser15 => Get(nameof(WindowKaiser15));
    public string WindowKaiser18 => Get(nameof(WindowKaiser18));
    public string WindowKaiser22 => Get(nameof(WindowKaiser22));
    public string OutputFormatLabel => Get(nameof(OutputFormatLabel));
    public string OutputFormatInt32Default => Get(nameof(OutputFormatInt32Default));
    public string OutputFormatFloat32 => Get(nameof(OutputFormatFloat32));
    public string ProcessingModeLabel => Get(nameof(ProcessingModeLabel));
    public string DirectSumCountLabel => Get(nameof(DirectSumCountLabel));
    public string Segment16 => Get(nameof(Segment16));
    public string Segment32 => Get(nameof(Segment32));
    public string Segment64 => Get(nameof(Segment64));
    public string Segment128 => Get(nameof(Segment128));
    public string Segment256 => Get(nameof(Segment256));
    public string Segment512 => Get(nameof(Segment512));
    public string Segment1024 => Get(nameof(Segment1024));
    public string Segment2048 => Get(nameof(Segment2048));
    public string Segment4096 => Get(nameof(Segment4096));
    public string GaplessLabel => Get(nameof(GaplessLabel));
    public string GaplessToolTip => Get(nameof(GaplessToolTip));
    public string Cancel => Get(nameof(Cancel));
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
