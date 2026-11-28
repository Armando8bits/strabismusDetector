# Configurar el teléfono para instalar la app

Pasos para un Samsung (probado como referencia: Galaxy A56). Los nombres de los menús pueden variar un poco según la versión de Android, y en otras marcas cambian.

La app necesita Android 7.0 o posterior y un teléfono de 64 bits.

## En el teléfono

1. **Activar las opciones de desarrollador:** *Ajustes → Acerca del teléfono → Información de software* y tocar **Número de compilación** 7 veces.
2. **Desactivar el Bloqueador automático:** *Ajustes → Seguridad y privacidad → Bloqueador automático*. Si está activado, impide la depuración por cable.
3. **Activar la depuración:** *Ajustes → Opciones de desarrollador → Depuración por USB*.
4. **Autorizar el equipo:** con el cable conectado y la pantalla desbloqueada, aceptar el aviso **«¿Permitir depuración por USB?»**. Si no aparece, desconectar y volver a conectar el cable.

No hace falta dejar de compartir internet por USB. Si el equipo se conecta a través del teléfono, la conexión puede cortarse un instante.

## En el equipo

Comprobar que el teléfono aparece:

```powershell
cd c:\miscreaciones\strabismusDetector\flutter_app
flutter devices
```

Compilar, instalar y abrir la app:

```powershell
flutter run --release
```

Si hay varios dispositivos (por ejemplo, también el emulador), añadir `-d` con el identificador del teléfono que muestra `flutter devices`.

Al abrir la primera sesión, la app pide permiso para usar la cámara.

## Si el teléfono no aparece

| Síntoma | Qué revisar |
|---------|-------------|
| No aparece en `flutter devices` | Que la depuración por USB esté activada y el Bloqueador automático desactivado |
| La opción *Depuración por USB* está en gris | El Bloqueador automático sigue activado |
| Aparece como `unauthorized` | Desbloquear el teléfono y aceptar el aviso de depuración |
| Sigue sin aparecer | Probar otro cable (algunos solo cargan) u otro puerto |

## Devolver el teléfono a la configuración original

Al terminar las pruebas, en este orden:

1. **Quitar la autorización del equipo:** *Ajustes → Opciones de desarrollador → Revocar autorizaciones de depuración por USB*.
2. **Apagar la depuración:** en la misma pantalla, desactivar **Depuración por USB**.
3. **Apagar las opciones de desarrollador:** desactivar el interruptor de la parte superior de esa pantalla. El menú puede desaparecer o quedar inactivo. Omitir este paso si ya se usaban antes.
4. **Reactivar la protección:** *Ajustes → Seguridad y privacidad → Bloqueador automático → Activar*.
5. **Desconectar el cable.**

Si se compartía internet por USB, dejarlo como se use normalmente.

### La app (opcional)

Puede quedarse instalada: sigue funcionando sin la depuración. Para quitarla, mantener pulsado el icono **Detector Estrabismo** y elegir **Desinstalar**.

**Al desinstalar se borran las sesiones y capturas.** Para conservar alguna, abrirla antes en **Sesiones guardadas** y usar el botón de compartir.
