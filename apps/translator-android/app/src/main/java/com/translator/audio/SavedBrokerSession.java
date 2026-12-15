package com.translator.audio;

import android.content.Context;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.GeneralSecurityException;
import java.security.KeyStore;
import java.security.ProviderException;

import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

final class SavedBrokerSession {
    private static final Object LOCK = new Object();
    private static final String KEYSTORE = "AndroidKeyStore";
    private static final int FORMAT_VERSION = 1;
    private static final int IV_BYTES = 12;
    private static final int TAG_BYTES = 16;
    private static final int MAX_TOKEN_BYTES = 4096;

    private final File file;
    private final String alias;
    private final byte[] brokerIdentity;

    SavedBrokerSession(Context context) {
        this(new File(context.getNoBackupFilesDir(), "broker-session"), "translator.broker-session.v1",
                BuildConfig.BROKER_URL, BuildConfig.GOOGLE_WEB_CLIENT_ID);
    }

    SavedBrokerSession(File file, String alias, String brokerUrl, String clientId) {
        this.file = file;
        this.alias = alias;
        brokerIdentity = (brokerUrl + '\0' + clientId).getBytes(StandardCharsets.UTF_8);
    }

    String load() {
        synchronized (LOCK) {
            try (var input = new DataInputStream(new FileInputStream(file))) {
                if (input.readUnsignedByte() != FORMAT_VERSION) {
                    return null;
                }
                byte[] iv = new byte[IV_BYTES];
                input.readFully(iv);
                int size = input.readUnsignedShort();
                if (size <= TAG_BYTES || size > MAX_TOKEN_BYTES + TAG_BYTES) {
                    return null;
                }
                byte[] ciphertext = new byte[size];
                input.readFully(ciphertext);
                if (input.read() != -1) {
                    return null;
                }
                SecretKey key = key(false);
                if (key == null) {
                    return null;
                }
                Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
                cipher.init(Cipher.DECRYPT_MODE, key, new GCMParameterSpec(TAG_BYTES * Byte.SIZE, iv));
                cipher.updateAAD(brokerIdentity);
                String token = new String(cipher.doFinal(ciphertext), StandardCharsets.US_ASCII);
                return valid(token) ? token : null;
            } catch (GeneralSecurityException | IOException | ProviderException | SecurityException e) {
                return null;
            }
        }
    }

    boolean save(String token) {
        if (!valid(token)) {
            return false;
        }
        synchronized (LOCK) {
            File staged = stagingFile();
            try {
                Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
                cipher.init(Cipher.ENCRYPT_MODE, key(true));
                cipher.updateAAD(brokerIdentity);
                byte[] iv = cipher.getIV();
                if (iv.length != IV_BYTES) {
                    return false;
                }
                byte[] ciphertext = cipher.doFinal(token.getBytes(StandardCharsets.US_ASCII));
                try (var stream = new FileOutputStream(staged); var output = new DataOutputStream(stream)) {
                    output.writeByte(FORMAT_VERSION);
                    output.write(iv);
                    output.writeShort(ciphertext.length);
                    output.write(ciphertext);
                    output.flush();
                    stream.getFD().sync();
                }
                Files.move(staged.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
                return true;
            } catch (GeneralSecurityException | IOException | ProviderException | SecurityException e) {
                return false;
            } finally {
                delete(staged);
            }
        }
    }

    boolean clear() {
        synchronized (LOCK) {
            delete(stagingFile());
            return delete(file);
        }
    }

    private File stagingFile() {
        return new File(file.getPath() + ".new");
    }

    private SecretKey key(boolean create) throws GeneralSecurityException, IOException {
        KeyStore store = KeyStore.getInstance(KEYSTORE);
        store.load(null);
        var existing = store.getKey(alias, null);
        if (existing instanceof SecretKey secret) {
            return secret;
        }
        if (!create || existing != null) {
            return null;
        }
        KeyGenerator generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE);
        generator.init(new KeyGenParameterSpec.Builder(alias,
                KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .setRandomizedEncryptionRequired(true)
                .build());
        return generator.generateKey();
    }

    private static boolean valid(String token) {
        return token != null && !token.isEmpty() && token.length() <= MAX_TOKEN_BYTES
                && token.chars().allMatch(character -> character >= 0x21 && character <= 0x7e);
    }

    private static boolean delete(File target) {
        try {
            Files.deleteIfExists(target.toPath());
            return true;
        } catch (IOException | SecurityException e) {
            return false;
        }
    }
}
