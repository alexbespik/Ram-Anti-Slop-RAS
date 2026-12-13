import Foundation

func run() throws {
    let options = try Options(Array(CommandLine.arguments.dropFirst()))
    if options.help {
        print(Options.usage)
        return
    }
    let collector = try Collector()
    while true {
        try autoreleasepool {
            let sample = try collector.sample(reserve: options.reserve)
            let data = options.json ? try sample.jsonLine() : Data(sample.human(options).utf8)
            try FileHandle.standardOutput.write(contentsOf: data)
        }
        guard let interval = options.interval else { return }
        Thread.sleep(forTimeInterval: interval)
    }
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("ras: \(error)\n".utf8))
    exit(EXIT_FAILURE)
}
