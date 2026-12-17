import AppKit
import CoreGraphics
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

/// One downscaled frame of one display, ready to send to a model.
public struct Frame: Sendable {
    public let jpeg: Data
    public let pixelSize: CGSize      // size of the JPEG the model sees
    public let screenSize: CGSize     // the display's size in points
    public let hash: UInt64           // hash of every pixel: equal hashes = "screen unchanged"
    public let capturedAt: Date
    public var origin: CGPoint = .zero   // the display's top-left corner in global points (non-zero on a second display)
    public var displayID: UInt32 = 0

    public init(jpeg: Data, pixelSize: CGSize, screenSize: CGSize, hash: UInt64, capturedAt: Date, origin: CGPoint = .zero, displayID: UInt32 = 0) {
        self.jpeg = jpeg; self.pixelSize = pixelSize; self.screenSize = screenSize; self.hash = hash; self.capturedAt = capturedAt
        self.origin = origin; self.displayID = displayID
    }

    /// Maps model pixel coordinates back to global screen points.
    public func toScreen(_ x: Double, _ y: Double) -> CGPoint {
        CGPoint(x: origin.x + x * screenSize.width / pixelSize.width, y: origin.y + y * screenSize.height / pixelSize.height)
    }
}

public enum Screen {
    public static var hasPermission: Bool { CGPreflightScreenCaptureAccess() }
    public static func requestPermission() { CGRequestScreenCaptureAccess() }

    public static func capture(maxWidth: Int = 1024, quality: Double = 0.55) async throws -> Frame {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        // The display you're working on: the one under the pointer (the agent's own cursor keeps it there while it acts).
        var ids = [CGDirectDisplayID](repeating: 0, count: 4), n: UInt32 = 0
        CGGetDisplaysWithPoint(CGEvent(source: nil)?.location ?? .zero, 4, &ids, &n)
        let wanted = n > 0 ? ids[0] : CGMainDisplayID()
        guard let display = content.displays.first(where: { $0.displayID == wanted }) ?? content.displays.first(where: { $0.displayID == CGMainDisplayID() })
                ?? content.displays.first else {
            throw ProviderError(message: "no display to capture")
        }
        let me = content.applications.filter { $0.processID == ProcessInfo.processInfo.processIdentifier }
        let filter = SCContentFilter(display: display, excludingApplications: me, exceptingWindows: [])
        let cfg = SCStreamConfiguration()
        let scale = min(1.0, Double(maxWidth) / Double(display.width))
        cfg.width = Int(Double(display.width) * scale)
        cfg.height = Int(Double(display.height) * scale)
        cfg.showsCursor = true
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
        return Frame(jpeg: encodeJPEG(image, quality: quality), pixelSize: CGSize(width: image.width, height: image.height),
                     screenSize: CGSize(width: display.width, height: display.height), hash: contentHash(image), capturedAt: Date(),
                     origin: CGDisplayBounds(display.displayID).origin, displayID: display.displayID)
    }

    public static func encodeJPEG(_ image: CGImage, quality: Double) -> Data {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return Data() }
        CGImageDestinationAddImage(dest, image, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        CGImageDestinationFinalize(dest)
        return data as Data
    }

    /// 64-bit average hash of an 8x8 grayscale thumbnail.
    /// Exact: any changed pixel changes it. (An 8x8 average hash missed small changes like a calculator's new digits,
    /// so the model was told the screen hadn't changed.)
    public static func contentHash(_ image: CGImage) -> UInt64 {
        guard let data = image.dataProvider?.data as Data? else { return UInt64.random(in: 1...UInt64.max) }   // unknown = changed
        var h = Hasher(); h.combine(data)
        return UInt64(bitPattern: Int64(h.finalize()))
    }

    /// The front app's name and up to three of its window titles.
    public static func frontApp() -> (name: String, titles: [String]) {
        let app = NSWorkspace.shared.frontmostApplication
        let name = app?.localizedName ?? "unknown"
        let pid = app?.processIdentifier ?? 0
        let list = (CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]]) ?? []
        let titles = list.filter { ($0[kCGWindowOwnerPID as String] as? Int32) == pid && ($0[kCGWindowLayer as String] as? Int) == 0 }
            .compactMap { $0[kCGWindowName as String] as? String }.filter { !$0.isEmpty }.prefix(3)
        return (name, Array(titles))
    }

    /// Short text context that is far cheaper than pixels: front app and its window titles.
    public static func focusSummary() -> String {
        let (name, titles) = frontApp()
        return "front app: \(name)" + (titles.isEmpty ? "" : "; windows: " + titles.joined(separator: " | "))
    }

    /// A small grayscale picture of the display under the pointer, without the pointer: for telling when it stops changing.
    public static func thumbnail(width: Int = 320) async throws -> [UInt8] {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        var ids = [CGDirectDisplayID](repeating: 0, count: 4), n: UInt32 = 0
        CGGetDisplaysWithPoint(CGEvent(source: nil)?.location ?? .zero, 4, &ids, &n)
        let wanted = n > 0 ? ids[0] : CGMainDisplayID()
        guard let display = content.displays.first(where: { $0.displayID == wanted }) ?? content.displays.first else { return [] }
        let me = content.applications.filter { $0.processID == ProcessInfo.processInfo.processIdentifier }
        let cfg = SCStreamConfiguration()
        cfg.width = width; cfg.height = max(1, width * display.height / max(1, display.width)); cfg.showsCursor = false
        let image = try await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(display: display, excludingApplications: me, exceptingWindows: []), configuration: cfg)
        return gray(image)
    }

    public static func gray(_ image: CGImage) -> [UInt8] {
        var px = [UInt8](repeating: 0, count: image.width * image.height)
        px.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(data: buf.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8, bytesPerRow: image.width,
                                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        return px
    }

    /// Share of pixels that visibly changed between two thumbnails (1 when they can't be compared).
    /// A blinking text cursor is a few pixels; a streaming reply adds whole words.
    public static func changedShare(_ a: [UInt8], _ b: [UInt8]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 1 }
        var n = 0
        for i in 0..<a.count where abs(Int(a[i]) - Int(b[i])) > 24 { n += 1 }
        return Double(n) / Double(a.count)
    }
}
