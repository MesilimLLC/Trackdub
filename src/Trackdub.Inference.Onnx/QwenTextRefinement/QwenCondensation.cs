using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.QwenTextRefinement;

/// <summary>One segment that overruns its slot after Pass 1. <paramref name="SourceText"/> is the original-language line used as a drift check.</summary>
public sealed record CondensationInputSegment(int Index, string DraftText, string SourceText, int HardMax, int TargetBudget);

public sealed record CondensationRequest(
    IReadOnlyList<CondensationInputSegment> Segments,
    string? TargetLanguage,
    string? PreferredModelAlias = null,
    bool RequirePreferredModelAlias = false);

public sealed record CondensedTextSegment(
    int Index,
    string Text,
    bool Accepted,
    TextRefinementGuardStatus GuardStatus,
    IReadOnlyList<string> AppliedCorrections);
