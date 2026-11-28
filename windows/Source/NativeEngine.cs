//
//  NativeEngine.cs
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

using System.Runtime.InteropServices;

namespace TrueOversample;

public enum ToePrecisionMode : int
{
    Default = 0,
    Compatible = 1,
    Conventional = 2
}

public enum ToeFilterWindowType : int
{
    Hann = 0,
    Kaiser15 = 1,
    Kaiser18 = 2,
    Kaiser22 = 3
}

public enum ToeLanguage : int
{
    System = 0,
    English = 1,
    Japanese = 2
}

public enum ToeFileState : int
{
    Pending = 0,
    Processing = 1,
    Completed = 2,
    Failed = 3,
    Cancelled = 4
}

[StructLayout(LayoutKind.Sequential)]
public struct ToeBatchOptions
{
    public int TapCount;
    public int SegmentSize;
    public int IsFloatOutput;
    public int PrecisionMode;
    public int UseAdjacentTrackPadding;
    public int WindowType;
}

[StructLayout(LayoutKind.Sequential)]
public struct ToeWavFormatInfo
{
    public uint SampleRate;
    public ushort Channels;
    public ushort BitsPerSample;
    public int IsFloatPcm;
    public ulong TotalFrames;
}

public static class NativeEngine
{
    private const string DllName = "TrueOversampleEngine.dll";

    [UnmanagedFunctionPointer(CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    public delegate void ToeStatusCallback(
        [MarshalAs(UnmanagedType.LPWStr)] string statusMessage,
        [MarshalAs(UnmanagedType.LPWStr)] string speedMessage,
        double overallProgress,
        IntPtr userData);

    [UnmanagedFunctionPointer(CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    public delegate void ToeFileStatusCallback(
        int fileIndex,
        int state,
        double fileProgress,
        [MarshalAs(UnmanagedType.LPWStr)] string detail,
        IntPtr userData);

    [DllImport(DllName, CallingConvention = CallingConvention.StdCall)]
    private static extern void ToeSetLanguage(int language);

    [DllImport(DllName, CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    private static extern int ToeGetGpuInfo(
        [Out] char[] outBuffer,
        int bufferChars);

    [DllImport(DllName, CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    private static extern int ToeGetCpuInfo(
        [Out] char[] outBuffer,
        int bufferChars);

    [DllImport(DllName, CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    private static extern int ToeProbeWavFormat(
        [MarshalAs(UnmanagedType.LPWStr)] string inputPath,
        out ToeWavFormatInfo outInfo);

    [DllImport(DllName, CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    private static extern unsafe int ToeProcessBatch(
        IntPtr[] inputPaths,
        int fileCount,
        [MarshalAs(UnmanagedType.LPWStr)] string outputDir,
        ref ToeBatchOptions options,
        ToeStatusCallback? onStatus,
        ToeFileStatusCallback? onFileStatus,
        int* cancelFlag,
        IntPtr userData,
        [Out] char[] outSummaryMessage,
        int summaryChars);

    [DllImport("shlwapi.dll", CharSet = CharSet.Unicode)]
    public static extern int StrCmpLogicalW(string psz1, string psz2);

    public static void SetLanguage(AppLanguage language)
    {
        try
        {
            ToeLanguage nativeLang = language == AppLanguage.Japanese
                ? ToeLanguage.Japanese
                : ToeLanguage.English;
            ToeSetLanguage((int)nativeLang);
        }
        catch
        {
            // Ignore if native DLL is unavailable during early startup
        }
    }

    public static (bool Available, string Info) GetGpuInfo()
    {
        try
        {
            var buf = new char[512];
            int rc = ToeGetGpuInfo(buf, buf.Length);
            int len = Array.IndexOf(buf, '\0');
            string text = len >= 0 ? new string(buf, 0, len) : new string(buf);
            return (rc != 0, text);
        }
        catch (Exception ex)
        {
            return (false, AppLocalization.Format("EngineLoadErrorFormat", ex.Message));
        }
    }

    public static (bool HasAvx2, string Info) GetCpuInfo()
    {
        try
        {
            var buf = new char[512];
            int rc = ToeGetCpuInfo(buf, buf.Length);
            int len = Array.IndexOf(buf, '\0');
            string text = len >= 0 ? new string(buf, 0, len) : new string(buf);
            return (rc >= 2, text);
        }
        catch (Exception ex)
        {
            return (false, AppLocalization.Format("EngineLoadErrorFormat", ex.Message));
        }
    }

    public static (int? SampleRate, int? BitDepth, bool IsFloatPcm) ProbeWavFormat(string path)
    {
        try
        {
            if (ToeProbeWavFormat(path, out var info) != 0 && info.BitsPerSample > 0)
            {
                int? sr = info.SampleRate > 0 ? (int)info.SampleRate : null;
                return (sr, (int)info.BitsPerSample, info.IsFloatPcm != 0);
            }
        }
        catch
        {
            // Treat format as unknown if header parsing fails
        }
        return (null, null, false);
    }

    public static unsafe (int ResultCode, string Summary) ProcessBatch(
        IReadOnlyList<string> inputPaths,
        string outputDir,
        ToeBatchOptions options,
        ToeStatusCallback onStatus,
        ToeFileStatusCallback onFileStatus,
        CancellationToken cancellationToken)
    {
        var pathPtrs = new IntPtr[inputPaths.Count];
        IntPtr cancelPtr = Marshal.AllocHGlobal(sizeof(int));
        try
        {
            Marshal.WriteInt32(cancelPtr, 0);
            for (int i = 0; i < inputPaths.Count; i++)
            {
                pathPtrs[i] = Marshal.StringToHGlobalUni(inputPaths[i]);
            }

            using var reg = cancellationToken.Register(() =>
            {
                Volatile.Write(ref *(int*)cancelPtr, 1);
            });

            var summaryBuf = new char[1024];
            int rc = ToeProcessBatch(
                pathPtrs,
                pathPtrs.Length,
                outputDir,
                ref options,
                onStatus,
                onFileStatus,
                (int*)cancelPtr,
                IntPtr.Zero,
                summaryBuf,
                summaryBuf.Length);

            int len = Array.IndexOf(summaryBuf, '\0');
            string summary = len >= 0 ? new string(summaryBuf, 0, len) : new string(summaryBuf);
            GC.KeepAlive(onStatus);
            GC.KeepAlive(onFileStatus);
            return (rc, summary);
        }
        finally
        {
            Marshal.FreeHGlobal(cancelPtr);
            for (int i = 0; i < pathPtrs.Length; i++)
            {
                if (pathPtrs[i] != IntPtr.Zero)
                {
                    Marshal.FreeHGlobal(pathPtrs[i]);
                }
            }
        }
    }
}
