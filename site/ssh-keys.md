---
public: true
published: true
title: SSH keys
---

# SSH keys

SSH (Secure Shell) is the tool you use to connect to a remote machine like OpenHPC from your terminal. An SSH key lets you log in to the OpenHPC cluster without typing your password every time. It also works when you copy files back and forth with `rsync` or `scp` (command-line tools for transferring files between computers). 

An SSH key is a pair of files that work like a padlock and a key. You put the public key on the cluster, and you keep the private key on your own computer. When the two match, SSH logs you in. See [a video from Veritasium](https://youtu.be/aoag03mSuXQ?si=JwEEwyQfCu1yVhHS&t=727) on how SSH key authentication works.

Never share your private key and never copy it to the cluster. When you create the key, set a passphrase (a short phrase that locks the key file) so that nobody can use it even if they get hold of the file.

Connect to the [Binghamton VPN](compute.md) before you run any of the commands below that talk to OpenHPC.

## Create a key pair

Open your terminal on your computer and run:

```bash
ssh-keygen -t ed25519
```

Here `-t ed25519` picks a modern, compact key format. Press Enter to accept the default location. This creates two files in `~/.ssh` (`~` is your home folder): `id_ed25519` is your private key, and `id_ed25519.pub` is your public key.

If you are on Windows, run the same command in PowerShell. Your files will be saved in `C:\Users\<you>\.ssh`.

## Copy the public key to the cluster

On macOS and Linux, run the command below and type your Binghamton password when asked:

```bash
ssh-copy-id <your_username>@openhpc.binghamton.edu
```

This adds your public key to `~/.ssh/authorized_keys` on the cluster, which is the file that lists the keys allowed to log in to your account.

If `ssh-copy-id` is not available on your computer (for example, on Windows), log in with your password and run these commands on the cluster. Replace the text in quotes with the contents of your `id_ed25519.pub` file:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo "<content of id_ed25519.pub>" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

The `chmod` commands set file permissions so SSH trusts these files: `700` means only you can open the `~/.ssh` folder, and `600` means only you can read or edit `authorized_keys`.

## Add a shortcut

Typing the full address every time gets old fast. On your computer, add these lines to `~/.ssh/config` (create the file if you do not have one yet):

```
Host openhpc
    HostName openhpc.binghamton.edu
    User <your_username>
    IdentityFile ~/.ssh/id_ed25519
```

Now you can just run `ssh openhpc` to log in. It will ask for your key passphrase instead of your Binghamton password.

## If it still asks for the password

Run `ssh -v openhpc` (`-v` turns on verbose mode, which prints each step as SSH connects) and look for lines that mention `id_ed25519`. Usually this happens because of file permissions on the cluster. Check that `~/.ssh` is set to `700`, `authorized_keys` is set to `600`, and your home folder is not writable by other users.

## Use GitHub from the cluster

You can also reuse the key on your computer for `git` on the cluster, so you never have to keep a private key on OpenHPC. First, add your public key to your GitHub account ([see how here](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account)).

Next, load your key into the SSH agent on your computer. The SSH agent is a small background program that keeps your unlocked key in memory so you do not have to keep typing your passphrase. On a Mac, run:

```bash
ssh-add --apple-use-keychain ~/.ssh/id_ed25519
```

On Linux, run `ssh-add ~/.ssh/id_ed25519`. Then add these lines to your `Host openhpc` block in `~/.ssh/config` (on Linux, leave out the `UseKeychain` line):

```
    ForwardAgent yes
    AddKeysToAgent yes
    UseKeychain yes
```

`ForwardAgent yes` turns on agent forwarding, which lets the cluster ask your computer's SSH agent to sign in to GitHub for you without copying the private key over. Only turn this on for `openhpc`, not for `Host *` (a wildcard that matches every server you connect to). Keep in mind that while you are logged in, anyone with root access (full administrator privileges) on the cluster can use your forwarded key.

To test that everything works, log in to OpenHPC and run `ssh -T git@github.com`. GitHub should greet you by your username.
