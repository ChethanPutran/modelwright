# Projects, users and security

A project separates one team's work from another's, and a role says what a person may do in it. Sign-in is off until you turn
it on, so a new installation is for one trusted user.

## In short

- **Without sign-in, everyone who reaches the API is an owner.** Keep the port on this machine, or turn sign-in on.
- **Four roles,** set for the workspace and for each project.
- **Secrets are encrypted** and steps use them by name, so the values stay out of settings and logs.
- **An audit log** records who changed what.
- **Steps are not sandboxed.** Anyone who may run pipelines must be trusted with the server.

```mermaid
flowchart LR
  R["Request<br/>token and project"] --> A{"Who is it?<br/>token or single sign-on"}
  A -->|"unknown"| N1["401"]
  A --> M{"Member of<br/>this project?"}
  M -->|"no"| N2["403"]
  M --> L{"Does the role<br/>allow the action?"}
  L -->|"no"| N2
  L -->|"yes"| W["Route does the work"]
  W --> AU["Audit log"]
```

## Turning sign-in on

| Way | Set | Who signs in |
|---|---|---|
| First administrator's token | `API_TOKENS`, which holds only the token's hash | The operator, who then creates users and tokens |
| Single sign-on | `OIDC_ISSUER` and `OIDC_CLIENT_ID` | People, through your identity provider. Their role can come from it |

People and scripts can also have personal tokens, which start with `lft_`. A token is shown once and only its hash is
stored. It can expire, be revoked, or carry a lower role than its owner. Invites are valid for 14 days.

## Roles

| Action | Viewer | Editor | Maintainer | Owner |
|---|---|---|---|---|
| Look at everything in the project | Yes | Yes | Yes | Yes |
| Create, edit and run | | Yes | Yes | Yes |
| Deploy, roll out, manage secrets, set checkpoint retention | | | Yes | Yes |
| Plugins, settings, users and everyone's tokens | | | | Yes |

In the API these roles are called `viewer`, `developer`, `maintainer` and `admin`. Everyone may open the **Default** project
with their workspace role. Any other project needs a membership, except for workspace owners, who can open all of them.

## Secrets

1. You store a value, such as a Hugging Face token, on the Secrets screen. It is encrypted at once with a key of its own.
2. A step's settings refer to it as `secret://NAME`. The reference, not the value, is saved with the run.
3. When the step starts, the platform checks that this stage may read the secret, hands over the value in memory and
   notes the use.
4. If the step prints the value, the log shows `***`.

The master key is `SECRETS_KEY`. Without it, a development server creates a key file in `var/keys`. That protects a
stolen copy of the database, but not a stolen disk. Production servers must set the key.

## What is protected, and how

| Risk | Protection |
|---|---|
| A scraper is pointed at an internal address | Private, loopback and cloud-metadata addresses are refused, also after a redirect |
| A step is given a path to any file of the server | Paths must lie in the runtime folder or a folder you listed in `INPUT_PATH_ROOTS` |
| A harmful zip file | Paths, links, file count and unpacked size are checked |
| A model file that runs code when loaded | Weights are stored as plain data and loaded without running code |
| Docker access, which equals root on the host | Only the deploy runner holds the Docker socket in Compose, and it can do a short list of things |
| A model server on the network | It listens on this machine only, and can require keys |
| A worker that sends forged results | Registered machines sign them |

## Before you expose it to a network

1. Turn sign-in on and check that a call without a token answers 401.
2. Set `SECRETS_KEY` to 32 random bytes in url-safe base64, and `ENVIRONMENT=production`.
3. Put a web server with TLS in front. The platform has none of its own.
4. Keep Redis, the object store and the deploy runner off the public network.
5. Set `DEBUG=false`, which also hides the interactive API pages.
6. Give deployments an API key.

## Where the code is

| Part | Code |
|---|---|
| Sign-in and roles | `core/tenancy/identity/` |
| Secrets | `core/tenancy/secrets/` |
| Audit log | `core/tenancy/audit/` |
| Design and policy | [D17](../design/d17-security-and-isolation.md), [SECURITY.md](https://github.com/ChethanPutran/modelwright/blob/main/SECURITY.md) |

## Limits

- Pipeline steps run with the rights of the server or worker process.
- Whoever holds the Redis password can read the settings of waiting steps (ISS-0202).
- The audit log does not record sign-ins yet (ISS-0080).
- A project bundle can be imported only where it was exported, because both sides need the same key (ISS-0187).
