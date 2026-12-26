import Foundation

enum AppleWorkerConstants {
    static let protocolVersion = "1.0"
    static let workerVersion = "0.1.0"
    static let backendId = "apple-native"
    static let speechAnalyzerEngineFamily = "speech-analyzer"
    static let maxReservedSpeechLocales = 5
    static let defaultAcquireTimeoutSeconds = 600
    static let xpcServiceName = "localspeechrecognition.xpc"
}

struct WorkerRequest: Codable {
    let id: String?
    let command: String
    let engineFamily: String?
    let locale: String?
    let audioPath: String?
    let timeoutSeconds: Int?
    let maxCacheGb: Double?
    let requestedAcceleration: String?
    let includeVolatileResults: Bool?
    let failOnEmptyFinal: Bool?
}

struct WorkerError: Codable {
    let code: String
    let message: String
    let retryable: Bool
    let detail: String?
}

struct WorkerMemorySnapshot: Codable {
    let clientRssBytes: UInt64?
    let clientPhysicalFootprintBytes: UInt64?
    let systemUmaTotalBytes: UInt64?
    let systemUmaAvailableBytes: UInt64?
    let systemUmaWiredBytes: UInt64?
    let systemUmaActiveBytes: UInt64?
    let measurementScope: String
    let samplingIntervalMs: Int?
    let unavailableTelemetry: [String]
}

struct WorkerAccelerationEvidence: Codable {
    let requested: String
    let planned: String?
    let verified: String?
    let verificationLevel: String
    let detail: String?
}

struct SpeechAssetMetadata: Codable {
    let bundleId: String?
    let assetVersion: String?
    let assetSizeBytes: UInt64?
    let installStatus: String
    let downloadDurationMs: Double?
    let reservedLocaleCount: Int?
    let maxReservedLocales: Int
    let supportedLocales: [String]?
    let installedLocales: [String]?
    let compatibleAudioFormats: [String]?
}

struct TranscriptSegmentPayload: Codable {
    let startSeconds: Double
    let endSeconds: Double
    let text: String
    let isFinal: Bool
    let alternativeCount: Int
}

struct TranscribePayload: Codable {
    let locale: String
    let audioDurationSeconds: Double
    let audioSampleRateHz: Int
    let audioChannels: Int
    let prepareToAnalyzeMs: Double
    let analyzeSequenceMs: Double
    let finalizeMs: Double
    let totalInferenceMs: Double
    let finalSegments: [TranscriptSegmentPayload]
    let volatileSegments: [TranscriptSegmentPayload]
    let fullText: String
    let cancelled: Bool
}

struct ProbePayload: Codable {
    let available: Bool
    let engineFamily: String
    let osVersion: String
    let osBuild: String
    let chipModel: String
    let reason: String?
    let asset: SpeechAssetMetadata?
}

struct AcquirePayload: Codable {
    let acquired: Bool
    let locale: String
    let engineFamily: String
    let asset: SpeechAssetMetadata
}

struct WorkerResponse: Codable {
    let id: String?
    let protocolVersion: String
    let workerVersion: String
    let backendId: String
    let ok: Bool
    let error: WorkerError?
    let probe: ProbePayload?
    let acquire: AcquirePayload?
    let transcribe: TranscribePayload?
    let memory: WorkerMemorySnapshot?
    let acceleration: WorkerAccelerationEvidence?
}
