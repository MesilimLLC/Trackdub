using System.CommandLine;
using System.CommandLine.Parsing;

using Trackdub.Cli.Handlers;
using Trackdub.Domain;
using Trackdub.Sdk;

namespace Trackdub.Cli.Commands;

/// <summary>
/// <c>providers list</c> plus <c>providers trt-rtx status|install|smoke</c> for EP discoverability,
/// the TensorRT RTX EP ABI plugin installer, and starter-pack smoke tests, and
/// <c>providers qnn status|install</c> for the Qualcomm QNN Windows ML catalog EP.
/// </summary>
internal static class ProvidersCommand
{
    public static Command Create()
    {
        var providersCommand = new Command("providers", """
            Inspect inference execution providers and install downloadable EP bundles.

            Examples:
              trackdub providers list
              trackdub providers trt-rtx status
              trackdub providers trt-rtx install --accept-license
              trackdub providers trt-rtx smoke
              trackdub providers cuda smoke
              trackdub providers tensorrt smoke
              trackdub providers qnn status
              trackdub providers qnn install --accept-license
              trackdub providers nvidia-runtime status
              trackdub providers nvidia-runtime install --accept-license
            """);

        providersCommand.Add(CreateListCommand());
        providersCommand.Add(CreateMatrixCommand());
        providersCommand.Add(CreatePrepareCommand());

        var trtRtxCommand = new Command("trt-rtx", "TensorRT RTX EP ABI plugin (Windows/Linux NVIDIA GPU).");
        trtRtxCommand.Add(CreateStatusCommand());
        trtRtxCommand.Add(CreateInstallCommand());
        trtRtxCommand.Add(CreateSmokeCommand());
        trtRtxCommand.Add(CreateVerifyCommand());
        providersCommand.Add(trtRtxCommand);
        providersCommand.Add(CreateProviderCommand(
            "cuda",
            "Native CUDA execution provider (NVIDIA GPU).",
            ExecutionProviderKind.Cuda));
        providersCommand.Add(CreateProviderCommand(
            "tensorrt",
            "Native TensorRT execution provider (NVIDIA GPU).",
            ExecutionProviderKind.TensorRt));
        providersCommand.Add(CreateQnnCommand());
        providersCommand.Add(CreateNvidiaRuntimeCommand());

        return providersCommand;
    }

    private static Command CreateProviderCommand(
        string name,
        string description,
        ExecutionProviderKind provider)
    {
        var providerCommand = new Command(name, description);
        providerCommand.Add(CreateProviderSmokeCommand(name, provider));
        return providerCommand;
    }

    private static Command CreateProviderSmokeCommand(string providerName, ExecutionProviderKind provider)
    {
        var command = new Command("smoke", $"""
            Run planner-style ONNX smoke tests for bundled models on the {providerName} execution provider.
            Skips models that are not cached locally.

            Examples:
              trackdub providers {providerName} smoke
              trackdub providers {providerName} smoke --model nemotron
            """);

        var modelFilterOption = new Option<string[]>("--model")
        {
            Description = "Limit smoke targets to labels or model references containing this value (repeatable, case-insensitive).",
            AllowMultipleArgumentsPerToken = true,
        };
        command.Options.Add(modelFilterOption);

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProviderSmokeHandler
                    .SmokeAsync(
                        factory,
                        provider,
                        parseResult.GetValue(modelFilterOption),
                        Console.Out,
                        Console.Error,
                        cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateMatrixCommand()
    {
        var command = new Command("matrix", """
            Run cached-model smoke tests across one or more execution providers.

            Examples:
              trackdub providers matrix --provider directml --provider qnn
              trackdub providers matrix --provider trt-rtx --model whisper --variant fp16
              trackdub providers matrix --list-targets
            """);

        var providerOption = new Option<string[]>("--provider")
        {
            Description = "Execution provider tag (repeatable).",
            AllowMultipleArgumentsPerToken = true,
        };
        var modelFilterOption = new Option<string[]>("--model")
        {
            Description = "Limit targets to model ids or aliases containing this value (repeatable).",
            AllowMultipleArgumentsPerToken = true,
        };
        var variantFilterOption = new Option<string[]>("--variant")
        {
            Description = "Limit targets to variant aliases (repeatable).",
            AllowMultipleArgumentsPerToken = true,
        };
        var listTargetsOption = new Option<bool>("--list-targets")
        {
            Description = "List cached manifest targets and exit without running smoke tests.",
            DefaultValueFactory = _ => false,
        };

        command.Options.Add(providerOption);
        command.Options.Add(modelFilterOption);
        command.Options.Add(variantFilterOption);
        command.Options.Add(listTargetsOption);

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            bool listTargets = parseResult.GetValue(listTargetsOption);
            string[] providerTokens = parseResult.GetValue(providerOption) ?? [];
            var providers = new List<ExecutionProviderKind>();

            foreach (string token in providerTokens)
            {
                if (!CliParseHelpers.TryParseExecutionProvider(token, out ExecutionProviderKind? kind, out string? warning))
                {
                    if (!string.IsNullOrWhiteSpace(warning))
                    {
                        await Console.Error.WriteLineAsync(warning).ConfigureAwait(false);
                    }
                    else
                    {
                        await Console.Error.WriteLineAsync(
                                $"Unknown execution provider '{token}'. Expected one of: {CliParseHelpers.FormatSupportedExecutionProviders()}.")
                            .ConfigureAwait(false);
                    }

                    return Program.ExitArgumentError;
                }

                if (!string.IsNullOrWhiteSpace(warning))
                {
                    await Console.Error.WriteLineAsync(warning).ConfigureAwait(false);
                }

                if (kind is ExecutionProviderKind parsed && !providers.Contains(parsed))
                {
                    providers.Add(parsed);
                }
            }

            if (!listTargets && providers.Count == 0)
            {
                await Console.Error.WriteLineAsync(
                        "At least one --provider is required unless --list-targets is used.")
                    .ConfigureAwait(false);
                return Program.ExitArgumentError;
            }

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProviderSmokeMatrixHandler
                    .MatrixAsync(
                        factory,
                        providers,
                        parseResult.GetValue(modelFilterOption),
                        parseResult.GetValue(variantFilterOption),
                        listTargets,
                        Console.Out,
                        Console.Error,
                        cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreatePrepareCommand()
    {
        var command = new Command("prepare", """
            Install and register a vendor execution provider after explicit license acceptance.

            Examples:
              trackdub providers prepare --provider qnn --accept-license
              trackdub providers prepare --provider trt-rtx --accept-license
              trackdub providers prepare --provider openvino-catalog --accept-license
            """);

        var providerOption = new Option<string>("--provider")
        {
            Description = "Provider tag: trt-rtx, qnn, openvino-catalog, vitisai, migraphx, directml, or cpu.",
            Required = true,
        };
        var acceptLicenseOption = new Option<bool>("--accept-license")
        {
            Description = "Accept the vendor license and persist acceptance for this machine.",
            DefaultValueFactory = _ => false,
        };

        command.Options.Add(providerOption);
        command.Options.Add(acceptLicenseOption);

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            string token = parseResult.GetValue(providerOption)!;
            if (!CliParseHelpers.TryParseExecutionProvider(token, out ExecutionProviderKind? kind, out string? warning))
            {
                if (!string.IsNullOrWhiteSpace(warning))
                {
                    await Console.Error.WriteLineAsync(warning).ConfigureAwait(false);
                }
                else
                {
                    await Console.Error.WriteLineAsync(
                            $"Unknown execution provider '{token}'. Expected one of: {CliParseHelpers.FormatSupportedExecutionProviders()}.")
                        .ConfigureAwait(false);
                }

                return Program.ExitArgumentError;
            }

            if (!string.IsNullOrWhiteSpace(warning))
            {
                await Console.Error.WriteLineAsync(warning).ConfigureAwait(false);
            }

            if (kind is not ExecutionProviderKind provider)
            {
                await Console.Error.WriteLineAsync(
                        "A specific --provider is required; 'auto' is not valid for providers prepare.")
                    .ConfigureAwait(false);
                return Program.ExitArgumentError;
            }

            bool acceptLicense = parseResult.GetValue(acceptLicenseOption);

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProviderPrepareHandler
                    .PrepareAsync(
                        factory,
                        provider,
                        acceptLicense,
                        Console.Out,
                        Console.Error,
                        cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateQnnCommand() =>
        CreateStatusInstallGroup(new StatusInstallSpec(
            Name: "qnn",
            Description: "Qualcomm QNN Windows ML catalog EP (Snapdragon NPU).",
            StatusDescription: """
                Probe QNN catalog EP readiness without downloading.

                Examples:
                  trackdub providers qnn status
                """,
            InstallDescription: """
                Download (when allowed), register, and probe the QNN Windows ML catalog EP.

                Examples:
                  trackdub providers qnn install --accept-license
                """,
            LicenseOptionDescription:
                "Persist Qualcomm QNN license acceptance in studio settings before install (required unless already accepted in Model Manager)",
            Status: QnnProvidersHandler.StatusAsync,
            Install: (factory, acceptLicense, cancellationToken) => QnnProvidersHandler.InstallAsync(
                factory, acceptLicense, Console.Out, Console.Error, cancellationToken)));

    private static Command CreateNvidiaRuntimeCommand() =>
        CreateStatusInstallGroup(new StatusInstallSpec(
            Name: "nvidia-runtime",
            Description: "Per-user CUDA runtime, cuDNN and TensorRT for the CUDA execution provider (Windows NVIDIA GPU).",
            StatusDescription: """
                Report which NVIDIA runtime components are installed, without downloading.

                Examples:
                  trackdub providers nvidia-runtime status
                """,
            InstallDescription: """
                Download and install the missing NVIDIA runtime components (multi-GB) into the per-user runtime folder.

                Examples:
                  trackdub providers nvidia-runtime install --accept-license
                """,
            LicenseOptionDescription:
                "Persist NVIDIA runtime license acceptance in studio settings before install (required unless already accepted)",
            Status: NvidiaRuntimeProvidersHandler.StatusAsync,
            Install: (factory, acceptLicense, cancellationToken) => NvidiaRuntimeProvidersHandler.InstallAsync(
                factory,
                new NvidiaRuntimeInstallOptions(acceptLicense, Console.Out, Console.Error),
                cancellationToken)));

    private sealed record StatusInstallSpec(
        string Name,
        string Description,
        string StatusDescription,
        string InstallDescription,
        string LicenseOptionDescription,
        Func<TrackdubSessionFactory, TextWriter, CancellationToken, Task<int>> Status,
        Func<TrackdubSessionFactory, bool, CancellationToken, Task<int>> Install);

    private static Command CreateStatusInstallGroup(StatusInstallSpec spec)
    {
        var group = new Command(spec.Name, spec.Description);

        var statusCommand = new Command("status", spec.StatusDescription);
        statusCommand.SetAction((parseResult, cancellationToken) => RunWithFactoryAsync(
            parseResult,
            factory => spec.Status(factory, Console.Out, cancellationToken),
            cancellationToken));

        var acceptLicenseOption = new Option<bool>("--accept-license")
        {
            Description = spec.LicenseOptionDescription,
            DefaultValueFactory = _ => false,
        };

        var installCommand = new Command("install", spec.InstallDescription)
        {
            acceptLicenseOption,
        };
        installCommand.SetAction((parseResult, cancellationToken) =>
        {
            bool acceptLicense = parseResult.GetValue(acceptLicenseOption);
            return RunWithFactoryAsync(
                parseResult,
                factory => spec.Install(factory, acceptLicense, cancellationToken),
                cancellationToken);
        });

        group.Add(statusCommand);
        group.Add(installCommand);
        return group;
    }

    private static async Task<int> RunWithFactoryAsync(
        ParseResult parseResult,
        Func<TrackdubSessionFactory, Task<int>> action,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
        if (factory is null)
        {
            return buildExitCode;
        }

        using (factory)
        {
            return await action(factory).ConfigureAwait(false);
        }
    }

    private static Command CreateListCommand()
    {
        var command = new Command("list", """
            List every execution-provider kind with canonical tag, aliases, availability, and remediation (JSON).

            Examples:
              trackdub providers list
            """);

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProvidersListHandler
                    .ListAsync(factory, Console.Out, cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateStatusCommand()
    {
        var command = new Command("status", """
            Probe TensorRT RTX plugin readiness without downloading.

            Examples:
              trackdub providers trt-rtx status
            """);

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await TrtRtxProvidersHandler
                    .StatusAsync(factory, Console.Out, cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateInstallCommand()
    {
        var acceptLicenseOption = new Option<bool>("--accept-license")
        {
            Description =
                "Persist NVIDIA TensorRT RTX license acceptance in studio settings before install (required unless already accepted in Model Manager)",
            DefaultValueFactory = _ => false,
        };

        var command = new Command("install", """
            Download (when allowed), register, and probe the TensorRT RTX EP ABI plugin.

            Examples:
              trackdub providers trt-rtx install --accept-license
            """)
        {
            acceptLicenseOption,
        };

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            bool acceptLicense = parseResult.GetValue(acceptLicenseOption);

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await TrtRtxProvidersHandler
                    .InstallAsync(factory, acceptLicense, Console.Out, Console.Error, cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateSmokeCommand()
    {
        var command = new Command("smoke", """
            Run planner-style ONNX smoke tests for bundled models not in the turbo starter-pack catalog.
            Skips Kokoro and models that are not cached locally.

            Examples:
              trackdub providers trt-rtx smoke
              trackdub providers trt-rtx smoke --model nemotron
            """);

        var modelFilterOption = new Option<string[]>("--model")
        {
            Description = "Limit smoke targets to labels or model references containing this value (repeatable, case-insensitive).",
            AllowMultipleArgumentsPerToken = true,
        };
        command.Options.Add(modelFilterOption);

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await TrtRtxProvidersHandler
                    .SmokeAsync(
                        factory,
                        parseResult.GetValue(modelFilterOption),
                        Console.Out,
                        Console.Error,
                        cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateVerifyCommand()
    {
        var command = new Command("verify", """
            Run the real TRT RTX smoke path against an explicit ONNX entry path (e.g. an
            Olive-recipe-staged output directory) instead of the model cache. Confirms the
            model loads and the effective provider is TensorRT RTX, not a silent CPU/DirectML
            fallback. Used by Olive validator scripts before trusting staged output.

            Examples:
              trackdub providers trt-rtx verify --model cgus/diar_streaming_sortformer_4spk-v2.1-onnx --entry build/sortformer-4spk-onnx-trtrtx-validated-fp16/onnx/model.onnx
            """);

        var modelOption = new Option<string>("--model")
        {
            Description = "Bundled manifest model id whose engine family/stage govern the smoke test.",
            Required = true,
        };
        var entryOption = new Option<string>("--entry")
        {
            Description = "Path to the ONNX entry file to verify (typically an Olive-staged output).",
            Required = true,
        };
        var variantOption = new Option<string?>("--variant")
        {
            Description = "Variant alias to record in the smoke request. Defaults to 'default'.",
        };
        command.Options.Add(modelOption);
        command.Options.Add(entryOption);
        command.Options.Add(variantOption);

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();

            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await TrtRtxProvidersHandler
                    .VerifyAsync(
                        factory,
                        parseResult.GetValue(modelOption)!,
                        parseResult.GetValue(entryOption)!,
                        parseResult.GetValue(variantOption),
                        Console.Out,
                        cancellationToken)
                    .ConfigureAwait(false);
            }
        });

        return command;
    }
}
