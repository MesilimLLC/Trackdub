import Foundation

enum AppleWorkerConstants {
    static let protocolVersion = "1.0"
    static let workerVersion = "0.2.0"
    static let backendId = "apple-native"
    static let speechAnalyzerEngineFamily = "speech-analyzer"
    static let fluidAudioEngineFamily = "fluid-audio"
    static let fluidAudioPackageRevision = "7e73ea3099706a21cf06e478c4440d1e9cdd0830"
    static let fluidAudioModelRepo = "FluidInference/speaker-diarization-coreml"
    static let fluidAudioModelRevision = "df2625ac79a7ac6b65ad868fee6d80f320da4232"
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
    let modelDirectory: String?
    let timeoutSeconds: Int?
    let maxCacheGb: Double?
    let requestedAcceleration: String?
    let includeVolatileResults: Bool?
    let failOnEmptyFinal: Bool?

    init(
        id: String?,
        command: String,
        engineFamily: String?,
        locale: String?,
        audioPath: String?,
        modelDirectory: String? = nil,
        timeoutSeconds: Int?,
        maxCacheGb: Double?,
        requestedAcceleration: String?,
        includeVolatileResults: Bool?,
        failOnEmptyFinal: Bool?
    ) {
        self.id = id
        self.command = command
        self.engineFamily = engineFamily
        self.locale = locale
        self.audioPath = audioPath
        self.modelDirectory = modelDirectory
        self.timeoutSeconds = timeoutSeconds
        self.maxCacheGb = maxCacheGb
        self.requestedAcceleration = requestedAcceleration
        self.includeVolatileResults = includeVolatileResults
        self.failOnEmptyFinal = failOnEmptyFinal
    }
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

struct FluidAudioBundleFilePayload: Codable {
    let path: String
    let sizeBytes: UInt64
    let sha256: String?
}

struct FluidAudioModelBundlePayload: Codable {
    let bundleName: String
    let bundlePath: String
    let totalBytes: UInt64
    let fileCount: Int
    let files: [FluidAudioBundleFilePayload]
}

struct FluidAudioModelMetadata: Codable {
    let modelRepo: String
    let modelRevision: String
    let packageRevision: String
    let modelsDirectory: String?
    let installStatus: String
    let downloadDurationMs: Double?
    let compilationDurationMs: Double?
    let cacheHit: Bool
    let excludedModels: [String]
    let bundles: [FluidAudioModelBundlePayload]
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

struct DiarizedTurnPayload: Codable {
    let speakerId: String
    let startSeconds: Double
    let endSeconds: Double
    let durationSeconds: Double
    let qualityScore: Double
}

struct DiarizePayload: Codable {
    let audioDurationSeconds: Double
    let audioSampleRateHz: Int
    let audioChannels: Int
    let audioLoadMs: Double
    let modelLoadMs: Double
    let modelCompilationMs: Double
    let segmentationMs: Double
    let embeddingExtractionMs: Double
    let speakerClusteringMs: Double
    let postProcessingMs: Double
    let totalInferenceMs: Double
    let totalProcessingMs: Double
    let turns: [DiarizedTurnPayload]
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
    let fluidAudioModels: FluidAudioModelMetadata?

    init(
        available: Bool,
        engineFamily: String,
        osVersion: String,
        osBuild: String,
        chipModel: String,
        reason: String?,
        asset: SpeechAssetMetadata?,
        fluidAudioModels: FluidAudioModelMetadata? = nil
    ) {
        self.available = available
        self.engineFamily = engineFamily
        self.osVersion = osVersion
        self.osBuild = osBuild
        self.chipModel = chipModel
        self.reason = reason
        self.asset = asset
        self.fluidAudioModels = fluidAudioModels
    }
}

struct AcquirePayload: Codable {
    let acquired: Bool
    let locale: String
    let engineFamily: String
    let asset: SpeechAssetMetadata?
    let fluidAudioModels: FluidAudioModelMetadata?

    init(
        acquired: Bool,
        locale: String,
        engineFamily: String,
        asset: SpeechAssetMetadata?,
        fluidAudioModels: FluidAudioModelMetadata? = nil
    ) {
        self.acquired = acquired
        self.locale = locale
        self.engineFamily = engineFamily
        self.asset = asset
        self.fluidAudioModels = fluidAudioModels
    }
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
    let diarize: DiarizePayload?
    let memory: WorkerMemorySnapshot?
    let acceleration: WorkerAccelerationEvidence?

    init(
        id: String?,
        protocolVersion: String,
        workerVersion: String,
        backendId: String,
        ok: Bool,
        error: WorkerError?,
        probe: ProbePayload?,
        acquire: AcquirePayload?,
        transcribe: TranscribePayload?,
        diarize: DiarizePayload? = nil,
        memory: WorkerMemorySnapshot?,
        acceleration: WorkerAccelerationEvidence?
    ) {
        self.id = id
        self.protocolVersion = protocolVersion
        self.workerVersion = workerVersion
        self.backendId = backendId
        self.ok = ok
        self.error = error
        self.probe = probe
        self.acquire = acquire
        self.transcribe = transcribe
        self.diarize = diarize
        self.memory = memory
        self.acceleration = acceleration
    }
}
