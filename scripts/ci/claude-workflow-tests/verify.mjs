import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { Lexer, Parser, Evaluator, data } from "@actions/expressions";
import { parse } from "yaml";
const repo = "MesilimLLC/Trackdub";
const { jobs, permissions, concurrency } = parse(readFileSync(process.argv[2],"utf8"));
const auth = jobs.authorize;
const agent = jobs.claude;
assert.deepEqual(permissions, {});
assert.equal(concurrency, undefined);
assert.equal(agent.needs, "authorize");
assert.equal(agent.if, undefined, "The privileged job must require successful authorization");
assert.equal(agent.concurrency?.queue, "max");
assert.equal(agent.concurrency?.["cancel-in-progress"], false);
const snapshotStep = agent.steps.find(step => step.name === "Snapshot agent guidance from the trusted checkout");
assert.ok(snapshotStep?.run.includes("CONTRIBUTING.md"), "Trusted guidance bundle must include CONTRIBUTING.md");
assert.ok(snapshotStep?.run.includes(".github/pull_request_template.md"), "Trusted guidance bundle must include .github/pull_request_template.md");
assert.equal(auth["continue-on-error"], undefined);
for (const step of auth.steps) assert.equal(step["continue-on-error"], undefined);
assert.deepEqual(auth.permissions, { "pull-requests": "read" });
const bash = process.env.TEST_BASH ?? "bash";
function evaluate(expr, github) {
  const ast = new Parser(new Lexer(`!(!(${expr}))`).lex().tokens, ["github"], []).parse();
  return new Evaluator(ast, JSON.parse(JSON.stringify({ github }), data.reviver)).evaluate().value;
}
// Execute only the read-only authorization steps. All gh output is local fixture data.
const fixtureApi = `
gh() {
  case "$2" in
    */collaborators/*) test "$AUTH_STATUS" = 0 || return "$AUTH_STATUS"; printf "%s" "$AUTH_ROLE";;
    */pulls/*) test "$HEAD_STATUS" = 0 || return "$HEAD_STATUS"; printf "%s" "$EXPECTED_HEAD";;
    *) return 64;;
  esac
}
`;
function allowsStep(step, permission, head, apiExit) {
  const env = {
    PATH: process.env.PATH,
    SystemRoot: process.env.SystemRoot,
    GITHUB_REPOSITORY: repo,
    COMMENTER: "member",
    PR_NUMBER: "17",
    AUTH_STATUS: apiExit === "permission" ? "22" : "0",
    HEAD_STATUS: apiExit === "head" ? "22" : "0",
    AUTH_ROLE: permission,
    EXPECTED_HEAD: head,
  };
  const result = spawnSync(bash, ["--noprofile", "--norc"], { input: fixtureApi + step.run, encoding: "utf8", env });
  if (result.error) throw result.error;
  return result.status === 0;
}
function preflight(github, permission, head, apiExit) {
  if (!evaluate(auth.if, github)) return false;
  return auth.steps
    .filter(step => !step.if || evaluate(step.if, github))
    .every(step => allowsStep(step, permission, head, apiExit));
}
const rows = [
  ["issue author", "issue_comment","issue","write",repo,"","User","MEMBER","@claude question",true],
  ["PR conversation", "issue_comment","pr","admin",repo,"","User","OWNER","@claude question",true],
  ["inline review", "pull_request_review_comment","pr","write",repo,"","User","COLLABORATOR","@claude question",true],
  ["read-only collaborator", "issue_comment","pr","read",repo,"","User","COLLABORATOR","@claude question",false],
  ["bot", "issue_comment","pr","write",repo,"","Bot","MEMBER","@claude question",false],
  ["missing mention", "issue_comment","pr","write",repo,"","User","MEMBER","thanks",false],
  ["unaffiliated", "issue_comment","pr","write",repo,"","User","NONE","@claude question",false],
  ["external PR conversation", "issue_comment","pr","write","Other/Repo","","User","MEMBER","@claude question",false],
  ["external inline review", "pull_request_review_comment","pr","write","Other/Repo","","User","MEMBER","@claude question",false],
  ["permission metadata unavailable", "issue_comment","pr","write",repo,"permission","User","MEMBER","@claude question",false],
  ["repository metadata unavailable", "issue_comment","pr","write",repo,"head","User","MEMBER","@claude question",false]
];
for (const [name,event,kind,permission,head,apiExit,type,association,body,expected] of rows) {
  const github = { event_name:event, repository:repo, actor:type === "Bot" ? "ci[bot]" : "member", event: {
    comment:{user:{type,login:"member"}, author_association:association,body},
    issue: {number:17, ...(kind === "pr" ? {pull_request:{url:"example"}} : {})},
    pull_request:{number:17,head:{repo:{full_name:head}}}
  }};
  assert.equal(preflight(github,permission,head,apiExit),expected,name);
}
console.log(`${rows.length} offline authorization contract cases passed.`);
