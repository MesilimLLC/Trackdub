using System.CommandLine;
using System.CommandLine.Parsing;

using Trackdub.Cli.Handlers;
using Trackdub.Sdk;

namespace Trackdub.Cli.Commands;

internal static class ProjectCommand
{
    public static Command Create()
    {
        var projectCommand = new Command("project", """
            Create and inspect Trackdub project spines without auto-starting transcription.

            Examples:
              trackdub project create --media ./video.mp4
              trackdub project info --project ./video.trackdub
              trackdub project open --project ./video.trackdub
            """);

        projectCommand.Add(CreateCreateCommand());
        projectCommand.Add(CreateIngestCommand());
        projectCommand.Add(CreateOpenCommand());
        projectCommand.Add(CreateInfoCommand());

        return projectCommand;
    }

    internal static Command CreateVisualMapCommand()
    {
        var project = new Option<string>("--project") { Required = true, Description = "Existing .trackdub project" };
        var json = new Option<bool>("--json") { Description = "Include the full stored revision as JSON" };
        var show = new Command("show", "Inspect the current speaker and visual evidence without running inference")
        {
            project,
            json
        };
        show.SetAction(async (ParseResult result, CancellationToken token) =>
        {
            using var factory = CliParseHelpers.TryBuildFactory(result, out int exitCode);
            return factory is null ? exitCode : await ProjectHandler.ShowVisualMapAsync(
                factory, result.GetValue(project)!, result.GetValue(json), Console.Out, token).ConfigureAwait(false);
        });
        return new Command("visual-map", "Inspect and review speaker and visual tracking data") { show, CreateReviewCommand() };
    }

    internal static Command CreateSemanticPromptCommand()
    {
        var command = new Command("semantic-prompt", "Preview optional native semantic text plus verified masks for one reviewed region");
        var (project, revision, speaker, track, start, end, frame) = AddReviewedRegionOptions(command);
        command.SetAction(async (ParseResult result, CancellationToken token) =>
        {
            using var factory = CliParseHelpers.TryBuildFactory(result, out int exitCode);
            return factory is null ? exitCode : await ProjectHandler.PreviewSemanticPromptAsync(factory,
                result.GetValue(project)!, result.GetValue(revision), result.GetValue(speaker), result.GetValue(track),
                result.GetValue(start), result.GetValue(end), result.GetValue(frame), Console.Out, token).ConfigureAwait(false);
        });
        return command;
    }

    internal static Command CreateSeparateRegionCommand()
    {
        var command = new Command("separate-region", "Extract a reviewed speaker from an exact source region with SAM-Audio Small TV");
        var (project, revision, speaker, track, start, end, frame) = AddReviewedRegionOptions(command);
        var conditioning = new Option<RegionalSeparationConditioning>("--conditioning")
        {
            Description = "Combined (default), GenericText, SemanticText, VisualOnly, or CombinedWithAnchors"
        };
        var anchors = new Option<string?>("--anchor-evidence")
        {
            Description = "Independent, verified region-clock diarization and speech evidence JSON"
        };
        var contextStart = new Option<long?>("--context-start-pts")
        {
            Description = "Optional original PTS at the start of the CED analysis audio"
        };
        var contextEnd = new Option<long?>("--context-end-pts")
        {
            Description = "Optional exclusive original PTS at the end of the CED analysis audio"
        };
        command.Add(contextStart);
        command.Add(contextEnd);
        command.Validators.Add(result =>
        {
            if (result.GetValue(contextStart).HasValue != result.GetValue(contextEnd).HasValue)
                result.AddError("Supply both CED analysis audio boundaries.");
        });
        command.Add(conditioning);
        command.Add(anchors);
        command.SetAction(async (ParseResult result, CancellationToken token) =>
        {
            using var factory = CliParseHelpers.TryBuildFactory(result, out int exitCode);
            if (factory is null) return exitCode;
            var request = new RegionalSeparationRequest(result.GetValue(revision), result.GetValue(speaker),
                result.GetValue(track), new(result.GetValue(start), result.GetValue(end)), result.GetValue(frame),
                result.GetValue(conditioning), SemanticAudioRange: result.GetValue(contextStart) is long contextFirst &&
                    result.GetValue(contextEnd) is long contextLast ? new(contextFirst, contextLast) : null);
            return await ProjectHandler.SeparateRegionAsync(factory, result.GetValue(project)!, request,
                result.GetValue(anchors), Console.Out, token).ConfigureAwait(false);
        });
        return command;
    }

    private static (Option<string> Project, Option<Guid> Revision, Option<Guid> Speaker, Option<Guid> Track,
        Option<long> Start, Option<long> End, Option<long> Frame) AddReviewedRegionOptions(Command command)
    {
        var project = new Option<string>("--project") { Required = true, Description = "Current .trackdub project" };
        var revision = new Option<Guid>("--revision") { Required = true };
        var speaker = new Option<Guid>("--speaker") { Required = true };
        var track = new Option<Guid>("--track") { Required = true };
        var start = new Option<long>("--start-pts") { Required = true, Description = "Inclusive original video stream PTS" };
        var end = new Option<long>("--end-pts") { Required = true, Description = "Exclusive original video stream PTS" };
        var frame = new Option<long>("--frame-pts") { Required = true, Description = "Exact reviewed original frame PTS within region" };
        command.Add(project);
        command.Add(revision);
        command.Add(speaker);
        command.Add(track);
        command.Add(start);
        command.Add(end);
        command.Add(frame);
        return (project, revision, speaker, track, start, end, frame);
    }

    private static Command CreateReviewCommand()
    {
        var project = new Option<string>("--project") { Required = true };
        var revision = new Option<Guid>("--revision") { Required = true, Description = "Revision ID from show --json" };
        var binding = new Option<int>("--binding") { Required = true, Description = "Zero-based proposal index in revision.map.bindings" };
        var decision = new Option<string>("--decision") { Required = true };
        decision.AcceptOnlyFromAmong("confirm", "reject");
        var command = new Command("review", "Review one identity link without approving synthesis")
        {
            project, revision, binding, decision
        };
        command.SetAction(async (ParseResult result, CancellationToken token) =>
        {
            using var factory = CliParseHelpers.TryBuildFactory(result, out int exitCode);
            return factory is null ? exitCode : await ProjectHandler.ReviewVisualMapAsync(
                factory, result.GetValue(project)!, result.GetValue(revision), result.GetValue(binding),
                result.GetValue(decision)!, Console.Out, token).ConfigureAwait(false);
        });
        return command;
    }

    private static Command CreateCreateCommand()
    {
        var mediaOption = new Option<string>("--media")
        {
            Description = "Path to the source media file",
            Required = true,
        };

        var nameOption = new Option<string?>("--name")
        {
            Description = "Project display name. Defaults to the media file stem",
        };

        var outputOption = new Option<string?>("--output")
        {
            Description = "Output directory for the project. Defaults to <media-stem>.trackdub adjacent to source media",
        };

        var command = new Command("create", """
            Register source media and create a project spine only.

            Examples:
              trackdub project create --media ./video.mp4
              trackdub project create --media ./video.mp4 --name Demo --output ./projects/demo.trackdub
            """)
        {
            mediaOption,
            nameOption,
            outputOption,
        };

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProjectHandler.CreateAsync(
                    factory,
                    parseResult.GetValue(mediaOption)!,
                    parseResult.GetValue(nameOption),
                    parseResult.GetValue(outputOption),
                    Console.Out,
                    cancellationToken).ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateIngestCommand()
    {
        var mediaOption = new Option<string>("--media")
        {
            Description = "Path to the source media file",
            Required = true,
        };

        var nameOption = new Option<string?>("--name")
        {
            Description = "Project display name. Defaults to the media file stem",
        };

        var outputOption = new Option<string?>("--output")
        {
            Description = "Output directory for the project. Defaults to <media-stem>.trackdub adjacent to source media",
        };

        var command = new Command("ingest", """
            Alias for project create.

            Examples:
              trackdub project ingest --media ./video.mp4
            """)
        {
            mediaOption,
            nameOption,
            outputOption,
        };

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProjectHandler.CreateAsync(
                    factory,
                    parseResult.GetValue(mediaOption)!,
                    parseResult.GetValue(nameOption),
                    parseResult.GetValue(outputOption),
                    Console.Out,
                    cancellationToken).ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateOpenCommand()
    {
        var projectOption = new Option<string>("--project")
        {
            Description = "Path to an existing .trackdub project directory",
            Required = true,
        };

        var command = new Command("open", """
            Validate and summarize an existing project spine.

            Examples:
              trackdub project open --project ./video.trackdub
            """)
        {
            projectOption,
        };

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProjectHandler.OpenAsync(
                    factory,
                    parseResult.GetValue(projectOption)!,
                    Console.Out,
                    cancellationToken).ConfigureAwait(false);
            }
        });

        return command;
    }

    private static Command CreateInfoCommand()
    {
        var projectOption = new Option<string>("--project")
        {
            Description = "Path to an existing .trackdub project directory",
            Required = true,
        };

        var command = new Command("info", """
            Show project artifacts and stage run history.

            Examples:
              trackdub project info --project ./video.trackdub
            """)
        {
            projectOption,
        };

        command.SetAction(async (ParseResult parseResult, CancellationToken cancellationToken) =>
        {
            TrackdubSessionFactory? factory = CliParseHelpers.TryBuildFactory(parseResult, out int buildExitCode);
            if (factory is null)
            {
                return buildExitCode;
            }

            using (factory)
            {
                return await ProjectHandler.InfoAsync(
                    factory,
                    parseResult.GetValue(projectOption)!,
                    Console.Out,
                    cancellationToken).ConfigureAwait(false);
            }
        });

        return command;
    }
}
