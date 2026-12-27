import Foundation

enum AppleWorkerConstants {
    static let protocolVersion = "1.0"
    static let workerVersion = "0.3.0"
    static let backendId = "apple-native"

    static let speechAnalyzerEngineFamily = "speech-analyzer"
    static let fluidAudioEngineFamily = "fluid-audio"
    static let fluidAudioParakeetEngineFamily = "fluid-audio-parakeet"
    static let fluidAudioKokoroEngineFamily = "fluid-audio-kokoro"
    static let whisperKitEngineFamily = "whisperkit"
    static let mlxQwen3TranslationEngineFamily = "mlx-qwen3-translation"
    static let mlxQwen3TtsEngineFamily = "mlx-qwen3-tts"

    static let fluidAudioPackageRevision = "7e73ea3099706a21cf06e478c4440d1e9cdd0830"
    static let fluidAudioModelRepo = "FluidInference/speaker-diarization-coreml"
    static let fluidAudioModelRevision = "df2625ac79a7ac6b65ad868fee6d80f320da4232"
    static let fluidAudioParakeetModelRepo = "FluidInference/parakeet-tdt-0.6b-v3-coreml"
    static let fluidAudioKokoroModelRepo = "FluidInference/kokoro-82m-coreml-v3"

    static let whisperKitPackageRevision = "65e902c3126d23ee1c0bfe1bbecea5216b108a68"
    static let whisperKitModelRepo = "argmaxinc/whisperkit-coreml"
    static let whisperKitDefaultQuantizedTurboVariant = "openai_whisper-large-v3-v20240930_turbo_632MB"

    static let mlxSwiftVersion = "0.33.0"
    static let mlxSwiftLmVersion = "3.33.0"
    static let mlxAudioSwiftRevision = "ea001a1087a813abd1d73d7267fb9f807bddb319"
    static let mlxQwen3TranslationModelRepo = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    static let mlxQwen3TranslationModelRevision = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
    static let mlxQwen3TtsModelRepo = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
    static let mlxQwen3TtsModelRevision = "049ef77fe8816b536193c0c25f9a214d17921282"

    static let maxReservedSpeechLocales = 5
    static let defaultAcquireTimeoutSeconds = 600
    static let xpcServiceName = "localspeechrecognition.xpc"
    static let anedServiceName = "aned"
}

struct TranslationSegmentInputPayload: Codable {
    let index: Int
    let startSeconds: Double
    let endSeconds: Double
    let text: String
}

struct TranslatedSegmentOutputPayload: Codable {
    let index: Int
    let startSeconds: Double
    let endSeconds: Double
    let text: String
}

struct WorkerRequest: Codable {
    let id: String?
    let command: String
    let engineFamily: String?
    let locale: String?
    let audioPath: String?
    let modelDirectory: String?
    let modelVariant: String?
    let sourceLanguage: String?
    let targetLanguage: String?
    let text: String?
    let segments: [TranslationSegmentInputPayload]?
    let voiceId: String?
    let speed: Float?
    let outputAudioPath: String?
    let referenceAudioPath: String?
    let referenceText: String?
    let allowUnquantizedTurbo: Bool?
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
        modelVariant: String? = nil,
        sourceLanguage: String? = nil,
        targetLanguage: String? = nil,
        text: String? = nil,
        segments: [TranslationSegmentInputPayload]? = nil,
        voiceId: String? = nil,
        speed: Float? = nil,
        outputAudioPath: String? = nil,
        referenceAudioPath: String? = nil,
        referenceText: String? = nil,
        allowUnquantizedTurbo: Bool? = nil,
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
        self.modelVariant = modelVariant
        self.sourceLanguage = sourceLanguage
        self.targetLanguage = targetLanguage
        self.text = text
        self.segments = segments
        self.voiceId = voiceId
        self.speed = speed
        self.outputAudioPath = outputAudioPath
        self.referenceAudioPath = referenceAudioPath
        self.referenceText = referenceText
        self.allowUnquantizedTurbo = allowUnquantizedTurbo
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
    let modelFolderBytes: UInt64?
    let mlxPeakMemoryBytes: UInt64?
    let metalAllocatedBytes: UInt64?
    let systemUmaTotalBytes: UInt64?
    let systemUmaAvailableBytes: UInt64?
    let systemUmaWiredBytes: UInt64?
    let systemUmaActiveBytes: UInt64?
    let measurementScope: String
    let samplingIntervalMs: Int?
    let unavailableTelemetry: [String]

    init(
        clientRssBytes: UInt64?,
        clientPhysicalFootprintBytes: UInt64?,
        modelFolderBytes: UInt64? = nil,
        mlxPeakMemoryBytes: UInt64? = nil,
        metalAllocatedBytes: UInt64? = nil,
        systemUmaTotalBytes: UInt64?,
        systemUmaAvailableBytes: UInt64?,
        systemUmaWiredBytes: UInt64?,
        systemUmaActiveBytes: UInt64?,
        measurementScope: String,
        samplingIntervalMs: Int?,
        unavailableTelemetry: [String]
    ) {
        self.clientRssBytes = clientRssBytes
        self.clientPhysicalFootprintBytes = clientPhysicalFootprintBytes
        self.modelFolderBytes = modelFolderBytes
        self.mlxPeakMemoryBytes = mlxPeakMemoryBytes
        self.metalAllocatedBytes = metalAllocatedBytes
        self.systemUmaTotalBytes = systemUmaTotalBytes
        self.systemUmaAvailableBytes = systemUmaAvailableBytes
        self.systemUmaWiredBytes = systemUmaWiredBytes
        self.systemUmaActiveBytes = systemUmaActiveBytes
        self.measurementScope = measurementScope
        self.samplingIntervalMs = samplingIntervalMs
        self.unavailableTelemetry = unavailableTelemetry
    }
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

struct TranslatePayload: Codable {
    let modelId: String
    let sourceLanguage: String
    let targetLanguage: String
    let modelLoadMs: Double
    let totalInferenceMs: Double
    let segments: [TranslatedSegmentOutputPayload]
    let metalCacheCleared: Bool
    let cancelled: Bool
}

struct SynthesizePayload: Codable {
    let modelId: String
    let voiceId: String
    let outputAudioPath: String
    let outputWavBytes: Int
    let sampleRateHz: Int
    let durationSamples: Int
    let audioDurationSeconds: Double
    let modelLoadMs: Double
    let totalInferenceMs: Double
    let metalCacheCleared: Bool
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
    let translate: TranslatePayload?
    let synthesize: SynthesizePayload?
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
        translate: TranslatePayload? = nil,
        synthesize: SynthesizePayload? = nil,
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
        self.translate = translate
        self.synthesize = synthesize
        self.memory = memory
        self.acceleration = acceleration
    }
}
