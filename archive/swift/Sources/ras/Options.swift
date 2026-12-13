struct Options {
    var reserve = 3 * gib
    var interval: Double?
    var detailed = false
    var explain = false
    var json = false
    var help = false

    init(_ arguments: [String]) throws {
        var args = arguments.makeIterator()
        func number(_ flag: String) throws -> Double {
            guard let raw = args.next(), raw.allSatisfy({ $0.isNumber || $0 == "." }),
                  let value = Double(raw), value.isFinite else {
                throw Failure("\(flag) requires a nonnegative decimal number")
            }
            return value
        }
        while let arg = args.next() {
            switch arg {
            case "--help": help = true
            case "-h": detailed = true
            case "--explain": explain = true; detailed = true
            case "--json": json = true
            case "--reserve":
                let bytes = try number(arg) * Double(gib)
                guard let rounded = UInt64(exactly: bytes.rounded(.up)) else {
                    throw Failure("--reserve exceeds the byte range")
                }
                reserve = rounded
            case "--watch":
                let seconds = try number(arg)
                guard seconds >= 0.1, seconds <= Double(UInt32.max) else {
                    throw Failure("--watch requires 0.1 to \(UInt32.max) seconds")
                }
                interval = seconds
            default: throw Failure("unknown argument: \(arg)")
            }
        }
        guard !json || !detailed else { throw Failure("--json cannot be combined with -h or --explain") }
    }

    static let usage = """
    RAM Anti-Slop — macOS memory accounting and allocation estimates
    Usage: ras [-h | --explain | --json] [--reserve GiB] [--watch seconds]

      (no options)   Quick memory summary
      -h             Show detailed human-readable counters
      --explain      Include sources, overlap and budget formulas
      --json         Write one JSON object per sample (bytes)
      --reserve GiB  Additional OS headroom (default 3; minimum 0)
      --watch sec    Repeat snapshots (minimum 0.1 seconds; Ctrl-C stops)
      --help         Show usage
    """
}
