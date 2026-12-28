import XCTest
@testable import MLXCore

/// The Settings screen's MTP controls (Speculative Decoding ▸ Multi-Token
/// Prediction). MTP is the model's OWN trained head — a Qwen 3.5/3.6 checkpoint
/// either ships an `mtp/` sidecar or it doesn't — so the server auto-loads it
/// and the app must stay silent at the defaults, exactly like every other
/// match-default flag (see the "ServerOptions defaults must mirror the Zig
/// server defaults" gotcha in CLAUDE.md).
final class MTPSettingsTests: XCTestCase {

    private func args(_ mutate: (inout ServerOptions) -> Void) -> [String] {
        var o = ServerOptions()
        mutate(&o)
        return o.toCLIArgs(physicalMemoryBytes: 64 * 1024 * 1024 * 1024)
    }

    /// Defaults are ON / auto — the same as the server's, MoE included — so a
    /// default launch emits no MTP flag.
    func testDefaultsEmitNoMtpFlag() {
        let a = args { _ in }
        XCTAssertFalse(a.contains("--no-mtp"))
        XCTAssertFalse(a.contains("--mtp-max-depth"))
        XCTAssertFalse(a.contains("--mtp"))
    }

    func testTurningMtpOffEmitsNoMtp() {
        let a = args { $0.enableMTP = false }
        XCTAssertTrue(a.contains("--no-mtp"))
    }

    /// The app stores 0 for automatic depth and omits the flag. Explicit
    /// maxima use the new flag; the server accepts only 1..8.
    func testFixedDepthIsEmittedButAutoIsNot() {
        let auto = args { $0.mtpDepth = 0 }
        XCTAssertFalse(auto.contains("--mtp-max-depth"))

        let fixed = args { $0.mtpDepth = 3 }
        guard let i = fixed.firstIndex(of: "--mtp-max-depth") else {
            return XCTFail("expected --mtp-max-depth in \(fixed)")
        }
        XCTAssertEqual(fixed[i + 1], "3")
    }

    /// Both are server-launch flags: changing either must raise the "restart to
    /// apply" banner, or the UI would claim a setting is live when it isn't.
    func testMtpFieldsTripTheRestartDetector() {
        let base = ServerOptions()

        var offMTP = base
        offMTP.enableMTP = false
        XCTAssertFalse(base.serverLaunchEquals(offMTP))

        var deeper = base
        deeper.mtpDepth = 4
        XCTAssertFalse(base.serverLaunchEquals(deeper))
    }

    /// A config written before these fields existed must decode with MTP ON and
    /// depth auto — a tolerant decode, not a throw that would reset the user's
    /// whole config (token included).
    func testConfigStoredBeforeMtpExistedDecodesToTheDefaults() throws {
        let legacy = #"{"host":"0.0.0.0","port":11234,"enablePLD":true}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: legacy)
        XCTAssertTrue(decoded.enableMTP)
        XCTAssertEqual(decoded.mtpDepth, 0)
    }

    /// The rows are rendered from this metadata — a missing entry means a
    /// silently absent control.
    func testTheUIHasCopyForBothControls() {
        XCTAssertNotNil(ServerOptions.serverFlagFields["enableMTP"])
        XCTAssertNotNil(ServerOptions.serverFlagFields["mtpDepth"])
        XCTAssertTrue(ServerOptions.serverFlagFields["enableMTP"]?.needsRestart ?? false)
    }

    // MARK: DSpark (DeepSeek-V4 draft stages)

    /// DSpark is OPT-IN server-side (the stages cost ~11 GB resident), so the
    /// app default is off and a default launch emits nothing.
    func testDefaultsEmitNoDsparkFlag() {
        XCTAssertFalse(args { _ in }.contains("--dspark"))
    }

    func testEnablingDsparkEmitsTheFlag() {
        XCTAssertTrue(args { $0.enableDSpark = true }.contains("--dspark"))
    }

    /// Configs stored before the field existed decode to the default (off).
    func testConfigStoredBeforeDsparkExistedDecodesToOff() throws {
        let legacy = #"{"host":"0.0.0.0","port":11234,"enablePLD":true}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: legacy)
        XCTAssertFalse(decoded.enableDSpark)
    }

    func testTheUIHasCopyForDspark() {
        XCTAssertNotNil(ServerOptions.serverFlagFields["enableDSpark"])
        XCTAssertTrue(ServerOptions.serverFlagFields["enableDSpark"]?.needsRestart ?? false)
    }

    // MARK: Acceptance, Greedy Tail, Context Ceiling, and DSV4.1 FlashAttention

    func testAcceptanceGreedyTailMaxCtxAndFlashAttnOmittedAtDefaults() {
        let a = args { _ in }
        XCTAssertFalse(a.contains("--mtp-typical"))
        XCTAssertFalse(a.contains("--mtp-tokenv3"))
        XCTAssertFalse(a.contains("--mtp-greedy-tail"))
        XCTAssertFalse(a.contains("--max-mtp-ctx"))
        XCTAssertFalse(a.contains("--dsv41-flash-attn"))
    }

    func testAcceptanceModesEmitExpectedFlags() {
        let typical = args { $0.mtpAcceptance = .typical }
        guard let ti = typical.firstIndex(of: "--mtp-typical") else {
            return XCTFail("expected --mtp-typical in \(typical)")
        }
        XCTAssertEqual(typical[ti + 1], "0.2")
        XCTAssertFalse(typical.contains("--mtp-tokenv3"))

        let tokenV3 = args { $0.mtpAcceptance = .tokenV3 }
        guard let vi = tokenV3.firstIndex(of: "--mtp-tokenv3") else {
            return XCTFail("expected --mtp-tokenv3 in \(tokenV3)")
        }
        XCTAssertEqual(tokenV3[vi + 1], "0.95")
        XCTAssertFalse(tokenV3.contains("--mtp-typical"))
    }

    func testGreedyTailMaxMtpCtxAndDsv41FlashAttnEmitAndTripRestart() {
        let base = ServerOptions()

        var tail = base
        tail.mtpGreedyTail = true
        XCTAssertTrue(tail.toCLIArgs().contains("--mtp-greedy-tail"))
        XCTAssertFalse(base.serverLaunchEquals(tail))

        var capped = base
        capped.maxMtpCtx = 163_840
        let capArgs = capped.toCLIArgs()
        guard let ci = capArgs.firstIndex(of: "--max-mtp-ctx") else {
            return XCTFail("expected --max-mtp-ctx in \(capArgs)")
        }
        XCTAssertEqual(capArgs[ci + 1], "163840")
        XCTAssertFalse(base.serverLaunchEquals(capped))
        XCTAssertEqual(ServerOptions.maxMtpCtxLabel(163_840), "160K")

        var flash = base
        flash.dsv41FlashAttn = true
        XCTAssertTrue(flash.toCLIArgs().contains("--dsv41-flash-attn"))
        XCTAssertFalse(base.serverLaunchEquals(flash))
    }

    func testLegacyBlobDecodesNewSpecAndFlashFieldsToDefaults() throws {
        let legacy = #"{"host":"0.0.0.0","port":11234,"enablePLD":true}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: legacy)
        XCTAssertEqual(decoded.mtpAcceptance, .exact)
        XCTAssertFalse(decoded.mtpGreedyTail)
        XCTAssertEqual(decoded.maxMtpCtx, 0)
        XCTAssertFalse(decoded.dsv41FlashAttn)
    }

    func testTheUIHasCopyForAcceptanceGreedyTailMaxCtxAndFlashAttn() {
        for key in ["mtpAcceptance", "mtpGreedyTail", "maxMtpCtx", "dsv41FlashAttn"] {
            XCTAssertNotNil(ServerOptions.serverFlagFields[key], "missing UI metadata for \(key)")
            XCTAssertTrue(ServerOptions.serverFlagFields[key]?.needsRestart ?? false)
        }
    }
}
