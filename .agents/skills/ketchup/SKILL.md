---
name: ketchup
description: "Catch the user up on this chat since their last message: where we are, how we got here and why, and where we're going next, leading with every call waiting on them. Use for /ketchup."
disable-model-invocation: true
---

# Ketchup

Catch the user up on this chat since the last message they wrote before
`/ketchup`. Notifications and subagent results are not their messages. Assume
they remember their last message and nothing after it.

Follow the repository [voice](../../../_shared/voice.md). Say what changed for
the user, not how you did it. Leave out hashes, file paths, commands and counts
unless the user needs one to act. Call each pull request, branch or agent by a
name the user would know.

## Gather what changed

Keep this turn read-only. Collect your own work since that message, reports
from subagents, and messages from anyone else in this chat. Read the
`## Open questions` of any Project brief this chat touched: each one waiting
on the user is an action item, even if this chat never touched it. Name the
brief it comes from, and don't copy the question elsewhere. List the open pull
requests with their checks and who each waits on. Check each number you will
show against its source, and say so when you correct one.

An action item is a call only the user can make: a product choice, an
approval, an irreversible step, or access you lack. Work you can do yourself
is not one. Never make up a call to fill the reply.

## Write the reply

Use these three headings, in this order.

### Where we are

One or two sentences: the state of the work, and how many calls wait on the
user. If nothing happened and nothing waits, say so and stop.

### How we got here, and why

Under 100 words, pictures first if the work produced screenshots. One bullet
per thing the user asked for: what came of it, why it went that way, and
whether it is done, running, failed or not checked. Never mark done something
that still waits on the user.

### Where we're going next

- **Needs you:** each call, about 30 words: the call, your pick, what it
  changes for users, the evidence, and its risk. A call one bullet can't carry
  follows the [human-call](../human-call/SKILL.md) skill. If none, write
  "Nothing needs you."
- **In progress:** each other open pull request or running session in one
  line, with what it waits on. If none, write "Nothing in progress."
- **Next for me:** one line, or "Nothing."

Never cut items to save words.
