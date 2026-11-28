//
//  MainWindow.xaml.cs
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

using System.Runtime.InteropServices;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.ApplicationModel.DataTransfer;
using Windows.Graphics;
using Windows.Storage.Pickers;
using Windows.UI;
using WinRT.Interop;

namespace TrueOversample;

public sealed partial class MainWindow : Window
{
    public TrueOversampleCore ViewModel { get; }

    private static readonly SolidColorBrush NormalOutlineBrush = new(Color.FromArgb(102, 128, 128, 128));
    private static readonly SolidColorBrush ActiveOutlineBrush = new(Color.FromArgb(255, 0, 188, 212));

    [DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(IntPtr hwnd);

    public MainWindow()
    {
        ViewModel = new TrueOversampleCore(DispatcherQueue);
        InitializeComponent();

        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);

        ApplyInitialWindowBounds();

        AppLocalization.Instance.LanguageChanged += OnLanguageChanged;
        Closed += (_, _) => AppLocalization.Instance.LanguageChanged -= OnLanguageChanged;
    }

    private void OnLanguageChanged()
    {
        RefreshComboBoxSelectionDisplay(WindowComboBox);
        RefreshComboBoxSelectionDisplay(OutputFormatComboBox);
        RefreshComboBoxSelectionDisplay(SegmentComboBox);
    }

    private static void RefreshComboBoxSelectionDisplay(ComboBox comboBox)
    {
        int idx = comboBox.SelectedIndex;
        if (idx < 0) return;
        comboBox.SelectedIndex = -1;
        comboBox.SelectedIndex = idx;
    }

    private void LanguageEnglish_Click(object sender, RoutedEventArgs e)
    {
        AppLocalization.Instance.CurrentLanguage = AppLanguage.English;
    }

    private void LanguageJapanese_Click(object sender, RoutedEventArgs e)
    {
        AppLocalization.Instance.CurrentLanguage = AppLanguage.Japanese;
    }

    private void ApplyInitialWindowBounds()
    {
        IntPtr hwnd = GetHwnd();
        uint dpi = GetDpiForWindow(hwnd);
        double scale = dpi > 0 ? dpi / 96.0 : 1.0;

        // Target client size in DIPs so all controls fit without scrolling at any DPI scale
        const double targetDipWidth = 640.0;
        const double targetDipHeight = 845.0;

        int clientWidth = (int)Math.Round(targetDipWidth * scale);
        int clientHeight = (int)Math.Round(targetDipHeight * scale);

        var displayArea = DisplayArea.GetFromWindowId(AppWindow.Id, DisplayAreaFallback.Primary);
        if (displayArea != null)
        {
            var workArea = displayArea.WorkArea;
            int margin = (int)Math.Round(32.0 * scale);
            clientWidth = Math.Min(clientWidth, Math.Max(320, workArea.Width - margin));
            clientHeight = Math.Min(clientHeight, Math.Max(320, workArea.Height - margin));
        }

        AppWindow.ResizeClient(new SizeInt32(clientWidth, clientHeight));

        if (displayArea != null)
        {
            var workArea = displayArea.WorkArea;
            var size = AppWindow.Size;
            int x = workArea.X + Math.Max(0, (workArea.Width - size.Width) / 2);
            int y = workArea.Y + Math.Max(0, (workArea.Height - size.Height) / 2);
            AppWindow.Move(new PointInt32(x, y));
        }
    }

    private IntPtr GetHwnd() => WindowNative.GetWindowHandle(this);

    private async Task<string?> PickOutputDirectoryAsync()
    {
        var picker = new FolderPicker
        {
            SuggestedStartLocation = PickerLocationId.MusicLibrary
        };
        picker.FileTypeFilter.Add("*");
        InitializeWithWindow.Initialize(picker, GetHwnd());

        var folder = await picker.PickSingleFolderAsync();
        return folder?.Path;
    }

    private async void SelectFilesButton_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel.IsProcessing) return;

        var picker = new FileOpenPicker
        {
            ViewMode = PickerViewMode.List,
            SuggestedStartLocation = PickerLocationId.MusicLibrary
        };
        picker.FileTypeFilter.Add(".wav");
        InitializeWithWindow.Initialize(picker, GetHwnd());

        var files = await picker.PickMultipleFilesAsync();
        if (files != null && files.Count > 0)
        {
            ViewModel.AddPaths(files.Select(f => f.Path));
        }
    }

    private async void SelectOutputDirButton_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel.IsProcessing) return;
        var path = await PickOutputDirectoryAsync();
        if (!string.IsNullOrWhiteSpace(path))
        {
            ViewModel.OutputDirectoryPath = path;
        }
    }

    private void SortFilesButton_Click(object sender, RoutedEventArgs e)
    {
        ViewModel.SortFilesByName();
    }

    private void ClearFilesButton_Click(object sender, RoutedEventArgs e)
    {
        ViewModel.ClearFiles();
    }

    private void MoveUpButton_Click(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement fe && fe.Tag is AudioFileItem item)
        {
            ViewModel.MoveFile(item, -1);
        }
    }

    private void MoveDownButton_Click(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement fe && fe.Tag is AudioFileItem item)
        {
            ViewModel.MoveFile(item, 1);
        }
    }

    private void RemoveFileButton_Click(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement fe && fe.Tag is AudioFileItem item)
        {
            ViewModel.RemoveFile(item);
        }
    }

    private async void StartButton_Click(object sender, RoutedEventArgs e)
    {
        await ViewModel.StartOversamplingAsync(PickOutputDirectoryAsync);
    }

    private void CancelButton_Click(object sender, RoutedEventArgs e)
    {
        ViewModel.CancelOversampling();
    }

    private void DropZone_DragOver(object sender, DragEventArgs e)
    {
        if (ViewModel.IsProcessing || !e.DataView.Contains(StandardDataFormats.StorageItems))
        {
            e.AcceptedOperation = DataPackageOperation.None;
            return;
        }
        e.AcceptedOperation = DataPackageOperation.Copy;
        e.DragUIOverride.Caption = AppLocalization.Get("DragAddWavCaption");
        DropZoneOutline.Stroke = ActiveOutlineBrush;
    }

    private void DropZone_DragLeave(object sender, DragEventArgs e)
    {
        DropZoneOutline.Stroke = NormalOutlineBrush;
    }

    private async void DropZone_Drop(object sender, DragEventArgs e)
    {
        DropZoneOutline.Stroke = NormalOutlineBrush;
        if (ViewModel.IsProcessing || !e.DataView.Contains(StandardDataFormats.StorageItems))
        {
            return;
        }

        var items = await e.DataView.GetStorageItemsAsync();
        if (items != null && items.Count > 0)
        {
            ViewModel.AddPaths(items.Select(i => i.Path));
        }
    }
}
