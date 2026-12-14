---
public: true
published: true
title: SSH keys
---

# SSH keys

An SSH key lets you log in to the OpenHPC cluster without typing your password each time. It also works for `rsync` and `scp`. The key is a pair of files. The cluster keeps the public key, and your computer keeps the private key. SSH logs you in when the two match.

Never share the private key and never copy it to the cluster. Set a passphrase when asked, so that a stolen file cannot be used.

## Create a key pair

On your computer, run:

```bash
ssh-keygen -t ed25519
```

Press Enter to accept the default location. This makes two files in `~/.ssh`. `id_ed25519` is the private key. `id_ed25519.pub` is the public key.

On Windows, run the same command in PowerShell. The files are in `C:\Users\<you>\.ssh`.

## Copy the public key to the cluster

On macOS and Linux, run this and type your Binghamton password when asked:

```bash
ssh-copy-id <your_username>@openhpc.binghamton.edu
```

This appends the public key to `~/.ssh/authorized_keys` on the cluster.

If `ssh-copy-id` is not available (Windows), log in with your password and run the following on the cluster. Replace the text in quotes with the content of `id_ed25519.pub`:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo "<content of id_ed25519.pub>" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

## Add a shortcut

On your computer, add this to `~/.ssh/config` (create the file if it does not exist):

```
Host openhpc
    HostName openhpc.binghamton.edu
    User <your_username>
    IdentityFile ~/.ssh/id_ed25519
```

Now `ssh openhpc` logs you in. It asks for the key passphrase, not the Binghamton password.

## If it still asks for the password

Run `ssh -v openhpc` and look for lines that mention `id_ed25519`. The usual cause is file permissions on the cluster. `~/.ssh` must be `700`, `authorized_keys` must be `600`, and your home folder must not be writable by others.

## Use GitHub from the cluster

You can reuse the key on your computer for `git` on the cluster, so that no private key is stored there. Add the public key to your GitHub account first ([how](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account)). Then load the key into the SSH agent on your computer. On a Mac:

```bash
ssh-add --apple-use-keychain ~/.ssh/id_ed25519
```

On Linux, run `ssh-add ~/.ssh/id_ed25519`. Then add these lines to the `Host openhpc` block in `~/.ssh/config`. On Linux, leave out `UseKeychain`.

```
    ForwardAgent yes
    AddKeysToAgent yes
    UseKeychain yes
```

Forward the agent only to `openhpc`, not to `Host *`. While you are logged in, anyone with root access on the cluster can use your key.

To check, log in and run `ssh -T git@github.com`. It greets you by your GitHub name.
