# One Windows helper per session. Requests and JPEGs travel through local pipes.
$ErrorActionPreference = 'Stop'
Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

public static class TableCapture {
    private delegate bool Visitor(IntPtr window, IntPtr arg);
    [DllImport("user32.dll")] private static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] private static extern bool EnumWindows(Visitor callback, IntPtr arg);
    [DllImport("user32.dll")] private static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll")] private static extern bool IsIconic(IntPtr window);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr window, StringBuilder title, int n);
    [StructLayout(LayoutKind.Sequential)]
    private struct Bounds { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] private static extern bool GetWindowRect(IntPtr window, out Bounds rect);

    private static Rectangle FindTable() {
        Rectangle found = Rectangle.Empty;
        EnumWindows(delegate(IntPtr window, IntPtr unused) {
            if (!IsWindowVisible(window) || IsIconic(window)) return true;
            StringBuilder title = new StringBuilder(256);
            GetWindowText(window, title, title.Capacity);
            if (!title.ToString().Contains("\u6b22\u4e50\u6597\u5730\u4e3b")) return true;
            Bounds b;
            if (!GetWindowRect(window, out b)) return true;
            Rectangle r = Rectangle.FromLTRB(b.Left, b.Top, b.Right, b.Bottom);
            if (r.Width < 600 || Math.Abs((double)r.Width / r.Height - 16.0/9) > 0.08) return true;
            found = r;
            return false;
        }, IntPtr.Zero);
        return found;
    }

    public static void Run(int x, int y, int width, int height) {
        SetProcessDPIAware();
        Stream input = Console.OpenStandardInput();
        BinaryWriter output = new BinaryWriter(Console.OpenStandardOutput());
        ImageCodecInfo jpeg = Array.Find(ImageCodecInfo.GetImageEncoders(), c => c.MimeType == "image/jpeg");
        using (EncoderParameters settings = new EncoderParameters(1)) {
            settings.Param[0] = new EncoderParameter(System.Drawing.Imaging.Encoder.Quality, 94L);
            while (input.ReadByte() == 1) {
                Rectangle rect = width > 0 ? new Rectangle(x, y, width, height) : FindTable();
                if (rect.IsEmpty) {
                    output.Write(0);
                } else {
                    using (Bitmap bitmap = new Bitmap(rect.Width, rect.Height, PixelFormat.Format24bppRgb))
                    using (MemoryStream buffer = new MemoryStream()) {
                        using (Graphics g = Graphics.FromImage(bitmap)) {
                            g.CopyFromScreen(rect.Location, Point.Empty, rect.Size);
                        }
                        bitmap.Save(buffer, jpeg, settings);
                        output.Write((int)buffer.Length);
                        output.Write(buffer.GetBuffer(), 0, (int)buffer.Length);
                    }
                }
                output.Flush();
            }
        }
    }
}
'@
