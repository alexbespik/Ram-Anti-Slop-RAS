@testable import ras

// Standalone Command Line Tools ship Swift Testing without XCTest.
#if canImport(XCTest)
import XCTest

func expectEqual<T: Equatable>(_ actual: @autoclosure () throws -> T, _ expected: T,
                               file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(try actual(), expected, file: file, line: line)
}

func expectRejected<T>(_ input: @autoclosure () throws -> T, _ context: String = "",
                       file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertThrowsError(try input(), context, file: file, line: line) { error in
        XCTAssertTrue(error is Failure, context, file: file, line: line)
    }
}
#else
import Testing

func expectEqual<T: Equatable>(_ actual: @autoclosure () throws -> T, _ expected: T,
                               location: SourceLocation = #_sourceLocation) {
    do {
        let value = try actual()
        #expect(value == expected, sourceLocation: location)
    } catch {
        Issue.record(error, sourceLocation: location)
    }
}

func expectRejected<T>(_ input: @autoclosure () throws -> T, _ context: String = "",
                       location: SourceLocation = #_sourceLocation) {
    #expect(throws: Failure.self, "\(context)", sourceLocation: location) { _ = try input() }
}
#endif
