# Working with the deepMask submodule

`app/deepMask` is a separate Git repository. The deepFCD repository stores its
URL in `.gitmodules` and records a specific deepMask commit, not a branch.
Changes to deepMask and changes to that recorded commit must be published
separately.

## Fork and initialize both repositories

1. On GitHub, fork both
   [deepFCD](https://github.com/NOEL-MNI/deepFCD) and
   [deepMask](https://github.com/NOEL-MNI/deepMask) into your account.
2. Register an SSH public key with GitHub and check the connection with
   `ssh -T git@github.com`. A successful authentication message is expected;
   this command may still exit with status 1 because GitHub provides no shell.
3. Clone your deepFCD fork without initializing its submodule yet. Replace
   `YOUR_USERNAME` with your GitHub username in all commands below:

   ```bash
   git clone git@github.com:YOUR_USERNAME/deepFCD.git
   cd deepFCD
   ```

4. Point the submodule at your deepMask fork, then initialize the commit
   recorded by deepFCD:

   ```bash
   git config -f .gitmodules submodule.app/deepMask.url \
     git@github.com:YOUR_USERNAME/deepMask.git
   git submodule sync app/deepMask
   git submodule update --init --recursive app/deepMask
   ```

   If the recorded commit is unavailable in your fork, first make that commit
   available there or select a commit that exists in your fork. Do not silently
   substitute a different version.

The changed `.gitmodules` should be committed and pushed in your deepFCD fork
when you are ready to share the new URL. An SSH URL requires every user and CI
environment cloning the submodule to have appropriate SSH access. A personal
SSH host alias such as `gh.personal` also requires matching local SSH
configuration; use `github.com` in shared configuration unless that alias is
available to everyone.

## Make and publish changes to deepMask

Run these commands from the deepFCD root. Submodules are normally checked out
at a detached HEAD, so create a branch before editing:

```bash
git -C app/deepMask switch -c update-deepmask
```

Edit and test deepMask, then commit and push its changes:

```bash
git -C app/deepMask status
git -C app/deepMask add <changed-files>
git -C app/deepMask commit -m "Update deepMask"
git -C app/deepMask push -u origin update-deepmask
```

Open a pull request in your deepMask fork and merge it into the desired branch
(for example, `main`). If that branch has advanced, integrate its changes on
your branch before merging. Do not force-push to resolve a rejected push without
understanding the implications.

## Update the commit recorded by deepFCD

After the deepMask changes are merged, fetch and check out the merged commit.
This example records the current tip of your deepMask fork's `main` branch:

```bash
git -C app/deepMask fetch origin
git -C app/deepMask switch --detach origin/main
git diff --submodule=log -- app/deepMask
```

Review the listed commits before recording the new pointer. Commit and push the
deepFCD change, including `.gitmodules` if you changed its URL:

```bash
git add .gitmodules app/deepMask
git commit -m "Update deepMask submodule"
git push
```

Publish the deepMask commit first: otherwise other users or CI may be unable to
retrieve the commit referenced by deepFCD.

## Update an existing checkout

After pulling a deepFCD commit, synchronize the URL and check out the exact
submodule commit it records:

```bash
git pull
git submodule sync --recursive
git submodule update --init --recursive
```

Check for local submodule changes first with `git -C app/deepMask status`;
commit or otherwise preserve them before switching commits. The update command
checks out the recorded commit, not necessarily the latest deepMask branch tip.
